"""Manage the lifetime of the asynchronous PostgreSQL checkpointer."""

import logging

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config.checkpoint_settings import (
    CheckpointSettings,
    get_checkpoint_settings,
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_checkpoint_store(
    settings: CheckpointSettings | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:

    if settings is None:
        settings = get_checkpoint_settings()

    pool = AsyncConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        timeout=settings.pool_timeout,
        open=False,
        name="aiops-checkpoint-pool",
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0,
        },
    )

    try:

        await pool.open(
            wait=True,
            timeout=settings.pool_timeout,
        )

        checkpointer = AsyncPostgresSaver(
            conn=pool,
        )

        logger.info("Checkpoint connection pool ready")

        yield checkpointer

    finally:

        await pool.close()

        logger.info("Checkpoint connection pool closed")
