"""Lesson 9.7.7: isolated PostgreSQL storage for approval checkpoints.

Reuse CHECKPOINT_DATABASE_URL and pool settings from .env, but confine
the approval connections to a dedicated schema. The existing investigation
and pgvector tables are unchanged.

Run once (and after upgrading the checkpoint package):
    python -m app.graphs.approval_checkpoint_store init

Verify database/schema/table availability:
    python -m app.graphs.approval_checkpoint_store check
"""

import argparse
import asyncio
import logging

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import ceil
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config.checkpoint_settings import (
    CheckpointSettings,
    get_checkpoint_settings,
)


logger = logging.getLogger(__name__)

# A fixed server-controlled namespace, not caller input.
APPROVAL_SCHEMA = "aiops_approval"

REQUIRED_TABLES = frozenset({
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
})


class ApprovalCheckpointConfigurationError(RuntimeError):
    """Schema or migrations are missing or cannot be verified."""


# -----------------------------------------------------------
# Connection settings
# -----------------------------------------------------------

def _connection_kwargs(
    settings: CheckpointSettings,
) -> dict[str, Any]:

    return {
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
        "connect_timeout": max(1, ceil(settings.pool_timeout)),
        # Intentionally no public or $user fallback. This explicitly
        # overrides any search_path/other libpq options in the original URL.
        "options": f"-csearch_path={APPROVAL_SCHEMA}",
    }


# -----------------------------------------------------------
# Schema and migration verification
# -----------------------------------------------------------

async def _verify_namespace(conn: AsyncConnection) -> None:

    async with conn.cursor() as cursor:

        await cursor.execute(
            """
            SELECT
                current_schema()::text AS schema_name,
                current_schemas(false)::text[] AS effective_path,
                current_setting('search_path') AS configured_path
            """
        )

        result = await cursor.fetchone()

    if (
        result is None
        or result["schema_name"] != APPROVAL_SCHEMA
        or result["effective_path"] != [APPROVAL_SCHEMA]
        or result["configured_path"] != APPROVAL_SCHEMA
    ):
        raise ApprovalCheckpointConfigurationError(
            "Approval checkpoint schema is missing, inaccessible, "
            "or incorrectly configured. Initialize the store first."
        )


async def _verify_tables_and_migrations(
    conn: AsyncConnection,
) -> None:

    await _verify_namespace(conn)

    # Query PostgreSQL's catalog using the exact schema name. Tables
    # with the same names in public do not satisfy this check.
    async with conn.cursor() as cursor:

        await cursor.execute(
            """
            SELECT c.relname::text AS table_name
            FROM pg_catalog.pg_class AS c
            JOIN pg_catalog.pg_namespace AS n
                ON n.oid = c.relnamespace
            WHERE n.nspname = %s
              AND c.relkind IN ('r', 'p')
            """,
            (APPROVAL_SCHEMA,),
        )

        rows = await cursor.fetchall()
        found = {row["table_name"] for row in rows}

        missing = REQUIRED_TABLES - found

        if missing:
            raise ApprovalCheckpointConfigurationError(
                "Approval checkpoint tables are missing: "
                + ", ".join(sorted(missing))
                + ". Run the initialization command."
            )

        # LangGraph's installed PostgreSQL saver owns its migration list.
        # Validate that initialization was completed for this package version.
        await cursor.execute(
            sql.SQL(
                "SELECT v FROM {}.checkpoint_migrations ORDER BY v"
            ).format(sql.Identifier(APPROVAL_SCHEMA))
        )

        versions = [row["v"] for row in await cursor.fetchall()]

    expected = list(range(len(AsyncPostgresSaver.MIGRATIONS)))

    if versions != expected:
        raise ApprovalCheckpointConfigurationError(
            "Approval checkpoint migration ledger does not match the "
            "installed package. Run initialization after upgrades; "
            "do not downgrade against a newer checkpoint schema."
        )


# -----------------------------------------------------------
# Explicit initialization: create schema and run migrations
# -----------------------------------------------------------

async def initialize_approval_checkpoint_store(
    settings: CheckpointSettings | None = None,
) -> None:

    settings = settings or get_checkpoint_settings()

    # The schema might not exist yet. PostgreSQL still allows a connection
    # with this search path, but unqualified application tables must not
    # be accessed until the schema is created and verified.
    async with await AsyncConnection.connect(
        conninfo=settings.database_url.get_secret_value(),
        **_connection_kwargs(settings),
    ) as conn:

        async with conn.cursor() as cursor:

            await cursor.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                    sql.Identifier(APPROVAL_SCHEMA)
                )
            )

        await _verify_namespace(conn)

        # Refuse an existing migration ledger from a newer saver version.
        # This prevents accidentally running an older saver against it.
        async with conn.cursor() as cursor:

            await cursor.execute(
                "SELECT to_regclass(%s) AS migrations_table",
                (f"{APPROVAL_SCHEMA}.checkpoint_migrations",),
            )

            existing = await cursor.fetchone()

            if existing and existing["migrations_table"] is not None:

                await cursor.execute(
                    sql.SQL(
                        "SELECT MAX(v) AS latest FROM {}.checkpoint_migrations"
                    ).format(sql.Identifier(APPROVAL_SCHEMA))
                )

                latest = (await cursor.fetchone())["latest"]

                if latest is not None and latest >= len(
                    AsyncPostgresSaver.MIGRATIONS
                ):
                    raise ApprovalCheckpointConfigurationError(
                        "Approval checkpoint schema is newer than the "
                        "installed checkpoint package"
                    )

        # Reuse LangGraph's migration implementation instead of inventing SQL
        # table definitions. DDL runs only in this explicit initialization.
        checkpointer = AsyncPostgresSaver(conn=conn)

        await checkpointer.setup()

        await _verify_tables_and_migrations(conn)

    logger.info(
        "Approval checkpoint schema initialized: %s",
        APPROVAL_SCHEMA,
    )


# -----------------------------------------------------------
# Runtime: open a separate, verified connection pool
# -----------------------------------------------------------

@asynccontextmanager
async def open_approval_checkpoint_store(
    settings: CheckpointSettings | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:

    settings = settings or get_checkpoint_settings()

    # Validate before creating a pool so missing migrations are reported
    # clearly rather than only surfacing as a pool acquisition timeout.
    async with await AsyncConnection.connect(
        conninfo=settings.database_url.get_secret_value(),
        **_connection_kwargs(settings),
    ) as preflight_conn:

        await _verify_tables_and_migrations(preflight_conn)

    pool = AsyncConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        timeout=settings.pool_timeout,
        open=False,
        name="aiops-approval-checkpoint-pool",
        kwargs=_connection_kwargs(settings),
        # Verify all newly created pool connections, including replacements.
        configure=_verify_namespace,
    )

    try:

        await pool.open(
            wait=True,
            timeout=settings.pool_timeout,
        )

        checkpointer = AsyncPostgresSaver(conn=pool)

        logger.info(
            "Approval checkpoint pool ready schema=%s",
            APPROVAL_SCHEMA,
        )

        yield checkpointer

    finally:

        await pool.close()

        logger.info(
            "Approval checkpoint pool closed schema=%s",
            APPROVAL_SCHEMA,
        )


# -----------------------------------------------------------
# Command line entry point
# -----------------------------------------------------------

async def _check() -> None:

    async with open_approval_checkpoint_store():

        print(
            f"Approval checkpoint store verified: {APPROVAL_SCHEMA}"
        )

        print("Checkpoint pool connection test PASSED")


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Manage the local approval checkpoint schema",
    )

    parser.add_argument(
        "command",
        choices=("init", "check"),
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    if args.command == "init":
        asyncio.run(initialize_approval_checkpoint_store())
        print("Approval checkpoint initialization PASSED")

    else:
        asyncio.run(_check())


if __name__ == "__main__":
    main()
