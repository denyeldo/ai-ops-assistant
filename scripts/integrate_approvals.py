"""Lesson 9.7.7: integrate approval workflows into the existing FastAPI app.

Run from the ai-ops-assistant project root:
    python scripts/integrate_approvals.py --dry-run
    python scripts/integrate_approvals.py

The script requires the completed Lesson 9.7.6 lifespan integration.
It preserves that lifespan, all routes, configuration and existing resources.
It only inserts imports, a new lifespan wrapper and one router registration.
The local approval demo is disabled unless AIOPS_APPROVAL_DEMO=1 is set in
the launching shell and the application environment is development or test.
"""

import argparse
import ast
import difflib
import os
import stat
import tempfile

from pathlib import Path


MAIN_PATH = Path("app/main.py")
BACKUP_NAME = "main.py.lesson977.bak"

PREVIOUS_LIFESPAN = "lifespan_with_investigations"
NEW_LIFESPAN = "lifespan_with_approvals"

BEGIN = "# BEGIN LESSON 9.7.7 APPROVAL LIFESPAN"
END = "# END LESSON 9.7.7 APPROVAL LIFESPAN"

REQUIRED_FILES = (
    "app/config/checkpoint_settings.py",
    "app/graphs/checkpoint_store.py",
    "app/graphs/approval_checkpoint_store.py",
    "app/graphs/approval_nodes.py",
    "app/graphs/approval_incident_triage_graph.py",
    "app/services/approval_incident_service.py",
    "app/controllers/approval_incident_controller.py",
    "app/schemas/approval.py",
    "app/controllers/investigation_controller.py",
)

IMPORTS = """import logging as _approval_logging
import os as _approval_os
from contextlib import asynccontextmanager as _approval_asynccontextmanager
from app.config.settings import get_settings as _approval_get_settings
from app.controllers.approval_incident_controller import (
    router as approval_incident_router,
)
from app.graphs.approval_checkpoint_store import open_approval_checkpoint_store
from app.graphs.approval_incident_triage_graph import (
    build_approval_incident_triage_graph,
)
from app.services.approval_incident_service import ApprovalIncidentService
from app.tools.tool_executor import ToolExecutor as ApprovalToolExecutor
"""


def lifespan_source(previous: str) -> str:

    return f'''{BEGIN}
@_approval_asynccontextmanager
async def lifespan_with_approvals(application):
    """Extend Lesson 9.7.6 with an opt-in, isolated approval store."""

    logger = _approval_logging.getLogger(__name__)

    application.state.approval_demo_enabled = False
    application.state.approval_incident_service = None

    # Preserve every existing application resource and its cleanup.
    async with {previous}(application) as existing_state:

        if _approval_os.environ.get("AIOPS_APPROVAL_DEMO") != "1":
            logger.info("Local approval demo disabled")
            yield existing_state
            return

        settings = _approval_get_settings()

        if settings.app_env not in {{"development", "test"}}:
            raise RuntimeError(
                "AIOPS_APPROVAL_DEMO requires development or test environment"
            )

        rag_chain = getattr(application.state, "rag_chain", None)

        if rag_chain is None:
            raise RuntimeError("Existing lifespan must initialize rag_chain")

        if getattr(application.state, "investigation_service", None) is None:
            raise RuntimeError("Lesson 9.7.6 investigation service is unavailable")

        # Separate pool and aiops_approval search path. No setup() or DDL
        # at startup; the store must have been initialized explicitly.
        async with open_approval_checkpoint_store() as approval_checkpointer:

            graph = build_approval_incident_triage_graph(
                chat_model=rag_chain.chat_model,
                rag_chain=rag_chain,
                tool_executor=ApprovalToolExecutor(),
                checkpointer=approval_checkpointer,
            )

            service = ApprovalIncidentService(graph=graph)

            # Expose the service only after all initialization succeeds.
            try:
                application.state.approval_incident_service = service
                application.state.approval_demo_enabled = True

                logger.info("Local approval investigation service initialized")

                yield existing_state

            finally:
                # Disable routes before closing the associated pool.
                application.state.approval_demo_enabled = False
                application.state.approval_incident_service = None

                logger.info("Local approval investigation service stopped")


{END}


'''


# -----------------------------------------------------------
# Non-destructive AST-assisted integration
# -----------------------------------------------------------

def source_offset(
    lines: list[str],
    line_number: int,
    byte_offset: int = 0,
) -> int:
    """AST columns are UTF-8 byte offsets, not character offsets."""

    prefix = lines[line_number - 1].encode("utf-8")[:byte_offset]

    return sum(len(line) for line in lines[:line_number - 1]) + len(
        prefix.decode("utf-8")
    )


def find_app_assignment(tree: ast.Module) -> tuple[ast.stmt, ast.Call]:

    matches = []

    for node in tree.body:

        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue

        if not any(
            isinstance(target, ast.Name) and target.id == "app"
            for target in targets
        ):
            continue

        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "FastAPI"
        ):
            matches.append((node, value))

    if len(matches) != 1:
        raise ValueError("Expected exactly one module-level app = FastAPI(...)")

    return matches[0]


def router_count(tree: ast.Module, router_name: str) -> int:

    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "app"
        and node.func.attr == "include_router"
        and bool(node.args)
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == router_name
        for node in ast.walk(tree)
    )


def _module_imports(tree: ast.Module) -> set[tuple[str, str, str | None]]:

    return {
        (node.module or "", alias.name, alias.asname)
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def integrate(source: str) -> str:

    tree = ast.parse(source, filename=str(MAIN_PATH))
    assignment, constructor = find_app_assignment(tree)

    lifespan_args = [
        kw.value for kw in constructor.keywords if kw.arg == "lifespan"
    ]

    if len(lifespan_args) != 1 or not isinstance(lifespan_args[0], ast.Name):
        raise ValueError("Expected FastAPI(lifespan=<existing function name>)")

    original = lifespan_args[0]

    if router_count(tree, "investigation_router") != 1:
        raise ValueError(
            "Expected the existing Lesson 9.7.6 investigation router exactly once"
        )

    if BEGIN in source or END in source:

        if (
            source.count(BEGIN) == 1
            and source.count(END) == 1
            and original.id == NEW_LIFESPAN
            and router_count(tree, "approval_incident_router") == 1
            and source.count(lifespan_source(PREVIOUS_LIFESPAN).rstrip()) == 1
            and _module_imports(ast.parse(IMPORTS)) <= _module_imports(tree)
        ):
            return source

        raise ValueError(
            "Partial or customized approval integration detected. Inspect main.py"
        )

    # Do not patch a different or manually altered application structure.
    if original.id != PREVIOUS_LIFESPAN:
        raise ValueError(
            "Expected lifespan_with_investigations from Lesson 9.7.6"
        )

    if not any(
        isinstance(node, ast.AsyncFunctionDef)
        and node.name == PREVIOUS_LIFESPAN
        and node.lineno < assignment.lineno
        for node in tree.body
    ):
        raise ValueError("Existing investigation lifespan was not found")

    if (
        router_count(tree, "approval_incident_router")
        or any(
            isinstance(node, (ast.Name, ast.FunctionDef, ast.AsyncFunctionDef))
            and getattr(node, "id", getattr(node, "name", None))
            in {
                NEW_LIFESPAN,
                "approval_incident_router",
                "ApprovalIncidentService",
                "open_approval_checkpoint_store",
                "build_approval_incident_triage_graph",
                "ApprovalToolExecutor",
            }
            for node in ast.walk(tree)
        )
        or any(
            module.startswith(
                (
                    "app.controllers.approval_incident_controller",
                    "app.graphs.approval_checkpoint_store",
                    "app.graphs.approval_incident_triage_graph",
                    "app.services.approval_incident_service",
                )
            )
            for module, _, _ in _module_imports(tree)
        )
    ):
        raise ValueError("Approval integration already appears in main.py")

    lines = source.splitlines(keepends=True)

    imports = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and node.lineno < assignment.lineno
    ]

    if not imports:
        raise ValueError("Expected module-level imports before app definition")

    last_import = imports[-1]
    import_end = source_offset(lines, last_import.end_lineno) + len(
        lines[last_import.end_lineno - 1]
    )
    wrapper_start = source_offset(lines, assignment.lineno)
    value_start = source_offset(lines, original.lineno, original.col_offset)
    value_end = source_offset(
        lines, original.end_lineno, original.end_col_offset,
    )
    assignment_end = source_offset(lines, assignment.end_lineno) + len(
        lines[assignment.end_lineno - 1]
    )

    if source[value_start:value_end] != PREVIOUS_LIFESPAN:
        raise ValueError("Could not safely identify existing lifespan argument")

    changes = [
        (assignment_end, assignment_end,
         "\n\napp.include_router(approval_incident_router)\n"),
        (value_start, value_end, NEW_LIFESPAN),
        (wrapper_start, wrapper_start, lifespan_source(PREVIOUS_LIFESPAN)),
        (import_end, import_end, "\n" + IMPORTS + "\n"),
    ]

    updated = source

    for start, end, replacement in sorted(
        changes, key=lambda item: item[0], reverse=True,
    ):
        updated = updated[:start] + replacement + updated[end:]

    compile(updated, str(MAIN_PATH), "exec")

    verified = ast.parse(updated)
    assert router_count(verified, "investigation_router") == 1
    assert router_count(verified, "approval_incident_router") == 1

    return updated


# -----------------------------------------------------------
# Backup and atomic replacement
# -----------------------------------------------------------

def atomic_write(path: Path, content: bytes, original: bytes) -> None:

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".main-lesson977-",
            delete=False,
        ) as handle:

            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))

        if path.read_bytes() != original or path.is_symlink():
            raise RuntimeError("main.py changed during integration")

        os.replace(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Safely integrate Lesson 9.7.7 into app/main.py",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show changes only",
    )
    args = parser.parse_args()

    if not MAIN_PATH.is_file() or MAIN_PATH.is_symlink():
        raise SystemExit("Run from the project root with a regular app/main.py")

    missing = [f for f in REQUIRED_FILES if not Path(f).is_file()]

    if missing:
        raise SystemExit("Missing lesson files:\n" + "\n".join(missing))

    original_bytes = MAIN_PATH.read_bytes()

    try:
        source = original_bytes.decode("utf-8")
        updated = integrate(source)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{exc}. No files modified.") from exc

    if updated == source:
        print("Approval integration already applied; no changes made.")
        return

    if args.dry_run:
        print("".join(difflib.unified_diff(
            source.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=str(MAIN_PATH),
            tofile=str(MAIN_PATH) + " (integrated)",
        )))
        print("Dry run only. No files modified.")
        return

    backup = MAIN_PATH.with_name(BACKUP_NAME)

    if MAIN_PATH.read_bytes() != original_bytes or MAIN_PATH.is_symlink():
        raise SystemExit("main.py changed; no files modified")

    try:
        # Exclusive creation: never overwrite an earlier backup.
        with backup.open("xb") as handle:
            handle.write(original_bytes)
        os.chmod(backup, stat.S_IMODE(MAIN_PATH.stat().st_mode))
    except FileExistsError:
        raise SystemExit(f"Backup already exists: {backup}. No replacement made.")

    try:
        atomic_write(MAIN_PATH, updated.encode("utf-8"), original_bytes)
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"{exc}. Restore from backup if needed: {backup}") from exc

    print("Updated:", MAIN_PATH)
    print("Backup:", backup)
    print("Existing lifespan and router registrations preserved.")
    print("Python syntax validation passed.")
    print("Approval demo remains disabled unless explicitly enabled.")


if __name__ == "__main__":
    main()
