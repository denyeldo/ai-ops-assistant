"""Lesson 9.7.6: bounded incident investigation with durable checkpoints."""

import argparse
import asyncio
import json
import logging

from operator import add
from time import perf_counter

from typing import (
    Annotated,
    Any,
    Literal,
)

from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.chains.rag_chain import RAGChain
from app.graphs.llm_incident_triage_graph import (
    LLMIncidentClassifier,
    clarify_incident,
)
from app.graphs.rag_incident_triage_graph import RAGInvestigationNodes
from app.graphs.tool_incident_triage_graph import (
    READ_ONLY_TOOLS,
    ToolInvestigationNodes,
    finalize_tool_incident,
)
from app.graphs.parallel_incident_triage_graph import (
    ParallelIncidentInput,
    ParallelIncidentOutput,
    ParallelInvestigationNodes,
    collect_parallel_results,
    dispatch_parallel,
    initialize_parallel_incident,
    route_parallel_investigation,
)
from app.tools.tool_executor import ToolExecutor


logger = logging.getLogger(__name__)

MAX_ATTEMPTS_PER_TARGET = 2  # Initial attempt + at most one retry.
MAX_TOTAL_RETRIES = 3
RETRY_DELAY_SECONDS = 0.25
GRAPH_RECURSION_LIMIT = 32
CHECKPOINT_HISTORY_LIMIT = 20

InvestigationTarget = Literal[
    "rag",
    "get_service_health",
    "get_recent_errors",
]

EvidenceStatus = Literal[
    "NEEDS_CLARIFICATION",
    "COMPLETE",
    "RUNBOOK_ONLY",
    "PARTIAL",
    "INSUFFICIENT",
    "UNAVAILABLE",
]

TerminationReason = Literal[
    "NEEDS_CLARIFICATION",
    "NO_RETRYABLE_FAILURE",
    "RETRY_BUDGET_EXHAUSTED",
]


class BoundedIncidentOutput(ParallelIncidentOutput, total=False):
    """Expose attempt counts and terminal investigation outcome."""

    evidence_status: EvidenceStatus
    termination_reason: TerminationReason | None
    attempt_counts: dict[str, int]
    attempt_history: list[dict[str, Any]]
    retry_count: int


class BoundedIncidentState(BoundedIncidentOutput, total=False):
    """Internal first-pass accumulators and the selected retry target."""

    parallel_tool_results: Annotated[list[dict[str, Any]], add]
    parallel_tool_calls: Annotated[int, add]
    retry_target: InvestigationTarget | None


def initialize_bounded_incident(state: BoundedIncidentState) -> dict:
    """Validate the input and start a fresh investigation budget."""
    return {
        **initialize_parallel_incident(state),
        "attempt_counts": {},
        "attempt_history": [],
        "retry_count": 0,
        "retry_target": None,
        "termination_reason": None,
    }


def record_initial_attempts(state: BoundedIncidentState) -> dict:
    """Record the first pass once, after all scheduled branches complete."""
    counts: dict[str, int] = {}
    history: list[dict[str, Any]] = []

    if state.get("rag_attempted"):
        counts["rag"] = 1
        history.append(
            {
                "target": "rag",
                "attempt": 1,
                "status": state["rag_status"],
            }
        )

    for entry in state.get("tool_results", []):
        name = entry["tool_name"]

        if name not in READ_ONLY_TOOLS or name in counts:
            raise RuntimeError("Unexpected initial tool execution result")

        counts[name] = 1
        history.append(
            {
                "target": name,
                "attempt": 1,
                "status": entry["status"],
                "error_code": entry.get("error_code"),
            }
        )

    return {
        "attempt_counts": counts,
        "attempt_history": history,
    }


def retryable_targets(
    state: BoundedIncidentState,
) -> list[InvestigationTarget]:
    """Only read-only operations with eligible failure statuses."""
    targets: list[InvestigationTarget] = []

    # The RAG adapter reports a generic RAG_ERROR, not a typed transient error.
    # Permit one recovery attempt with the same original question and filter.
    if state.get("rag_attempted") and state.get("rag_status") == "RAG_ERROR":
        targets.append("rag")

    if state.get("service_name") and state.get("environment"):
        by_name = {
            entry["tool_name"]: entry
            for entry in state.get("tool_results", [])
        }

        for name in ("get_service_health", "get_recent_errors"):
            result = by_name.get(name)

            if (
                result
                and result["status"] == "ERROR"
                and result.get("error_code") == "TOOL_EXECUTION_FAILED"
            ):
                targets.append(name)

    return targets


def classify_evidence(state: BoundedIncidentState) -> EvidenceStatus:
    """Describe evidence availability, not incident resolution or truth."""
    if (
        state.get("classification_status") != "VALID"
        or state.get("category") == "NEEDS_CLARIFICATION"
    ):
        return "NEEDS_CLARIFICATION"

    answered = state.get("rag_status") == "ANSWERED"
    successes = sum(
        result["status"] == "SUCCESS"
        for result in state.get("tool_results", [])
    )

    if answered and successes == len(READ_ONLY_TOOLS):
        return "COMPLETE"

    if answered and not (
        state.get("service_name") and state.get("environment")
    ):
        return "RUNBOOK_ONLY"

    if answered or successes:
        return "PARTIAL"

    if state.get("rag_status") == "INSUFFICIENT_CONTEXT":
        return "INSUFFICIENT"

    return "UNAVAILABLE"


def evaluate_evidence(state: BoundedIncidentState) -> dict:
    """Choose one allowed failed target, or terminate the loop."""
    evidence_status = classify_evidence(state)

    if evidence_status == "NEEDS_CLARIFICATION":
        return {
            "evidence_status": evidence_status,
            "retry_target": None,
            "termination_reason": "NEEDS_CLARIFICATION",
        }

    candidates = retryable_targets(state)
    attempts = state["attempt_counts"]

    if state["retry_count"] < MAX_TOTAL_RETRIES:
        for target in candidates:
            if 1 <= attempts.get(target, 0) < MAX_ATTEMPTS_PER_TARGET:
                return {
                    "evidence_status": evidence_status,
                    "retry_target": target,
                    "termination_reason": None,
                }

    return {
        "evidence_status": evidence_status,
        "retry_target": None,
        "termination_reason": (
            "RETRY_BUDGET_EXHAUSTED"
            if candidates
            else "NO_RETRYABLE_FAILURE"
        ),
    }


def route_retry(
    state: BoundedIncidentState,
) -> Literal["retry", "finalize"]:
    return "retry" if state.get("retry_target") is not None else "finalize"


class RetryInvestigationNode:
    """Re-execute a single failed lookup, never the whole initial graph."""

    def __init__(
        self,
        investigation: ParallelInvestigationNodes,
        tool_nodes: ToolInvestigationNodes,
    ):
        self.investigation = investigation
        self.tool_nodes = tool_nodes

    async def retry_failed_target(self, state: BoundedIncidentState) -> dict:
        target = state.get("retry_target")
        counts = dict(state["attempt_counts"])

        # Recheck the deterministic policy at the execution boundary.
        if (
            target is None
            or target not in retryable_targets(state)
            or not 1 <= counts.get(target, 0) < MAX_ATTEMPTS_PER_TARGET
            or state["retry_count"] >= MAX_TOTAL_RETRIES
        ):
            raise RuntimeError("Retry target is not permitted by policy")

        logger.info(
            "Retry read-only investigation: target=%s attempt=%s",
            target,
            counts[target] + 1,
        )

        await asyncio.sleep(RETRY_DELAY_SECONDS)

        if target == "rag":
            # Reuse the same classification, original question and filter.
            update = await self.investigation.investigate_runbook(state)
            entry = {
                "target": target,
                "attempt": counts[target] + 1,
                "status": update["rag_status"],
            }

        else:
            # Isolate the old sequential accumulator so this invocation
            # yields exactly one result without duplicating past evidence.
            local_state = {
                **state,
                "tool_results": [],
                "tool_calls_attempted": 0,
            }
            node = (
                self.tool_nodes.get_service_health
                if target == "get_service_health"
                else self.tool_nodes.get_recent_errors
            )
            delta = await node(local_state)
            results = delta["tool_results"]

            if (
                len(results) != 1
                or results[0]["tool_name"] != target
                or delta["tool_calls_attempted"] != 1
            ):
                raise RuntimeError("Invalid retry tool delta")

            # The public evidence contains only the latest result per tool.
            # Past attempt statuses are retained separately in history.
            latest = {
                item["tool_name"]: item
                for item in state["tool_results"]
            }

            if target not in latest:
                raise RuntimeError("Cannot retry a tool never attempted")

            latest[target] = results[0]

            update = {
                "tool_results": [
                    latest[name] for name in READ_ONLY_TOOLS
                ],
                "tool_calls_attempted": state["tool_calls_attempted"] + 1,
            }
            entry = {
                "target": target,
                "attempt": counts[target] + 1,
                "status": results[0]["status"],
                "error_code": results[0].get("error_code"),
            }

        counts[target] += 1

        return {
            **update,
            "attempt_counts": counts,
            "attempt_history": [
                *state["attempt_history"],
                entry,
            ],
            "retry_count": state["retry_count"] + 1,
            "retry_target": None,
        }


def finalize_bounded_incident(state: BoundedIncidentState) -> dict:
    """Finalize once, after the latest evidence has been evaluated."""
    result = finalize_tool_incident(state)

    return {
        **result,
        "guidance": (
            result["guidance"]
            + f"\n\nInvestigation evidence: {state['evidence_status']}. "
              f"Read-only retries: {state['retry_count']}. "
              f"Stop reason: {state['termination_reason']}. "
              "Evidence completeness does not establish a verified root "
              "cause or authorize a payment, FX booking, or service restart."
        ),
    }


def build_bounded_incident_triage_graph(
    chat_model: ChatOllama,
    rag_chain: RAGChain,
    tool_executor: ToolExecutor,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build the same bounded graph, optionally persisting its state."""
    classifier = LLMIncidentClassifier(chat_model)
    tool_nodes = ToolInvestigationNodes(tool_executor)
    investigation = ParallelInvestigationNodes(
        rag_nodes=RAGInvestigationNodes(rag_chain),
        tool_nodes=tool_nodes,
    )
    retry_node = RetryInvestigationNode(investigation, tool_nodes)

    builder = StateGraph(
        BoundedIncidentState,
        input_schema=ParallelIncidentInput,
        output_schema=BoundedIncidentOutput,
    )

    builder.add_node("initialize_incident", initialize_bounded_incident)
    builder.add_node("classify_incident", classifier.classify)
    builder.add_node("dispatch_parallel", dispatch_parallel)
    builder.add_node("investigate_runbook", investigation.investigate_runbook)
    builder.add_node("investigate_rag_only", investigation.investigate_runbook)
    builder.add_node("get_service_health", investigation.get_service_health)
    builder.add_node("get_recent_errors", investigation.get_recent_errors)
    builder.add_node("collect_parallel_results", collect_parallel_results)
    builder.add_node("request_clarification", clarify_incident)
    builder.add_node("record_initial_attempts", record_initial_attempts)
    builder.add_node("evaluate_evidence", evaluate_evidence)
    builder.add_node("retry_failed_target", retry_node.retry_failed_target)
    builder.add_node("finalize_response", finalize_bounded_incident)

    builder.add_edge(START, "initialize_incident")
    builder.add_edge("initialize_incident", "classify_incident")
    builder.add_conditional_edges(
        "classify_incident",
        route_parallel_investigation,
        {
            "parallel": "dispatch_parallel",
            "rag_only": "investigate_rag_only",
            "clarify": "request_clarification",
        },
    )

    branches = [
        "investigate_runbook",
        "get_service_health",
        "get_recent_errors",
    ]

    for name in branches:
        builder.add_edge("dispatch_parallel", name)

    builder.add_edge(branches, "collect_parallel_results")

    for name in (
        "collect_parallel_results",
        "investigate_rag_only",
        "request_clarification",
    ):
        builder.add_edge(name, "record_initial_attempts")

    builder.add_edge("record_initial_attempts", "evaluate_evidence")

    builder.add_conditional_edges(
        "evaluate_evidence",
        route_retry,
        {
            "retry": "retry_failed_target",
            "finalize": "finalize_response",
        },
    )

    # This backward edge creates the loop.
    builder.add_edge("retry_failed_target", "evaluate_evidence")

    builder.add_edge("finalize_response", END)

    return builder.compile(checkpointer=checkpointer)


def checkpoint_config(thread_id: str) -> RunnableConfig:
    """Use one UUID per investigation; keep the recursion policy unchanged."""
    return {
        "configurable": {
            "thread_id": str(UUID(thread_id)),
        },
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }


async def verify_retries(*, checkpointed: bool = False) -> None:
    """Exercise the actual runtime with mocked I/O, optionally in-memory persistence."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from app.graphs.llm_incident_triage_graph import IncidentClassification
    from app.tools.tool_executor import ToolExecutionResult

    case = {
        "question": "Investigate an FX booking timeout.",
        "service_name": "payment-service",
        "environment": "production",
    }

    def mock_answer(status: str):
        answered = status == "ANSWERED"
        return SimpleNamespace(
            status=status,
            answer=(
                "Mock: verify original booking state. [S1]"
                if answered
                else "Mock: insufficient context."
            ),
            request_id="MOCK-RAG",
            llm_used=answered,
            sources=(
                [SimpleNamespace(model_dump=lambda **kwargs: {
                    "source_id": "S1", "document_id": "fx-timeout-runbook",
                    "excerpt": "Verify original booking state.",
                })]
                if answered else []
            ),
            retrieval=SimpleNamespace(
                model_dump=lambda **kwargs: {"candidate_count": int(answered)}
            ),
        )

    async def run_case(
        rag_effects,
        tool_outcomes,
        category="FX_TIMEOUT",
        payload=None,
        pause=False,
    ):
        model = Mock()
        classify = AsyncMock(return_value={
            "parsed": IncidentClassification(category=category),
            "parsing_error": None,
        })
        model.with_structured_output.return_value = Mock(ainvoke=classify)
        rag_chain = Mock(ask=AsyncMock(side_effect=rag_effects))
        calls = {name: 0 for name in READ_ONLY_TOOLS}

        async def mock_tool(tool_name, arguments, request):
            index = calls[tool_name]
            calls[tool_name] += 1
            status, code = tool_outcomes[tool_name][index]
            return ToolExecutionResult(
                tool_name=tool_name,
                status=status,
                latency_ms=0.0,
                data=(
                    {"data_source": "SIMULATED", "verified_live_data": False}
                    if status == "SUCCESS" else None
                ),
                error_code=code,
            )

        executor = Mock(execute=AsyncMock(side_effect=mock_tool))
        request_payload = case if payload is None else payload

        if checkpointed:
            from langgraph.checkpoint.memory import InMemorySaver

            saver = InMemorySaver()
            config = checkpoint_config(str(uuid4()))
            graph = build_bounded_incident_triage_graph(
                model, rag_chain, executor, checkpointer=saver,
            )

            if pause:
                # Deliberately stop after the first pass has been recorded.
                await graph.ainvoke(
                    request_payload,
                    config=config,
                    durability="sync",
                    interrupt_after=["record_initial_attempts"],
                )
                snapshot = await graph.aget_state(config)
                assert tuple(snapshot.next) == ("evaluate_evidence",)
                assert snapshot.values["retry_count"] == 0
                assert rag_chain.ask.await_count == 1
                assert all(count == 1 for count in calls.values())

                # Recompile against the same saver to demonstrate recovery.
                graph = build_bounded_incident_triage_graph(
                    model, rag_chain, executor, checkpointer=saver,
                )
                result = await graph.ainvoke(
                    None,
                    config=config,
                    durability="sync",
                )
            else:
                result = await graph.ainvoke(
                    request_payload,
                    config=config,
                    durability="sync",
                )

            snapshot = await graph.aget_state(config)
            assert not snapshot.next
            for field in (
                "retry_count",
                "attempt_counts",
                "attempt_history",
                "evidence_status",
                "termination_reason",
            ):
                assert snapshot.values[field] == result[field]

            history_count = 0
            async for _ in graph.aget_state_history(config, limit=2):
                history_count += 1
            assert history_count == 2

        else:
            graph = build_bounded_incident_triage_graph(
                model, rag_chain, executor,
            )
            result = await graph.ainvoke(
                request_payload,
                config={"recursion_limit": GRAPH_RECURSION_LIMIT},
            )

        assert classify.await_count == 1
        assert result["verified_live_data"] is False
        assert result["actions_executed"] is False
        return result, rag_chain.ask.await_count, calls

    success = ("SUCCESS", None)
    failure = ("ERROR", "TOOL_EXECUTION_FAILED")

    result, rag_calls, calls = await run_case(
        [ConnectionError("mock temporary failure"), mock_answer("ANSWERED")],
        {
            "get_service_health": [failure, success],
            "get_recent_errors": [success],
        },
        pause=checkpointed,
    )
    assert rag_calls == 2 and calls == {
        "get_service_health": 2, "get_recent_errors": 1,
    }
    assert result["retry_count"] == 2
    assert result["evidence_status"] == "COMPLETE"
    assert result["tool_status"] == "SUCCESS"
    assert len(result["tool_results"]) == 2
    assert result["tool_calls_attempted"] == 3
    assert "[S1]" in result["guidance"]
    print("PASS: failed RAG and health recovered; successful errors not repeated.")

    result, rag_calls, calls = await run_case(
        [ConnectionError("mock persistent failure")] * 2,
        {name: [failure, failure] for name in READ_ONLY_TOOLS},
    )
    assert rag_calls == 2 and all(count == 2 for count in calls.values())
    assert result["retry_count"] == MAX_TOTAL_RETRIES
    assert result["termination_reason"] == "RETRY_BUDGET_EXHAUSTED"
    assert result["evidence_status"] == "UNAVAILABLE"
    assert len(result["attempt_history"]) == 6
    print("PASS: persistent failures terminate at the fixed retry budget.")

    result, rag_calls, calls = await run_case(
        [mock_answer("INSUFFICIENT_CONTEXT")],
        {
            "get_service_health": [("REJECTED", "SCOPE_VIOLATION")],
            "get_recent_errors": [("ERROR", "INVALID_TOOL_RESPONSE")],
        },
    )
    assert rag_calls == 1 and all(count == 1 for count in calls.values())
    assert result["retry_count"] == 0
    assert result["termination_reason"] == "NO_RETRYABLE_FAILURE"
    print("PASS: rejection, invalid evidence and insufficient context are not retried.")

    result, rag_calls, calls = await run_case(
        [], {}, category="NEEDS_CLARIFICATION",
    )
    assert rag_calls == 0 and sum(calls.values()) == 0
    assert result["retry_count"] == 0
    assert result["termination_reason"] == "NEEDS_CLARIFICATION"
    print("PASS: ambiguous input skips all investigations.")

    result, rag_calls, calls = await run_case(
        [mock_answer("ANSWERED")],
        {},
        payload={"question": "FX timeout"},
    )
    assert rag_calls == 1 and sum(calls.values()) == 0
    assert result["tool_status"] == "SKIPPED_MISSING_SCOPE"
    assert result["evidence_status"] == "RUNBOOK_ONLY"
    print("PASS: no tool execution without explicit request scope.")

    if checkpointed:
        print("PASS: checkpoint history, pause/resume, and persisted final states.")



async def show_checkpoint_history(
    graph,
    config: RunnableConfig,
) -> None:
    """Display the most recent checkpoint headers, not raw incident evidence."""
    entries = []

    async for snapshot in graph.aget_state_history(
        config,
        limit=CHECKPOINT_HISTORY_LIMIT,
    ):
        values = snapshot.values
        entries.append(
            {
                "checkpoint_id": (
                    snapshot.config.get("configurable", {}).get("checkpoint_id")
                ),
                "step": (snapshot.metadata or {}).get("step"),
                "created_at": snapshot.created_at,
                "next_nodes": list(snapshot.next),
                "retry_count": values.get("retry_count"),
                "evidence_status": values.get("evidence_status"),
                "termination_reason": values.get("termination_reason"),
            }
        )

    if not entries:
        raise ValueError("No checkpoint history found for the supplied thread ID")

    print(json.dumps(entries, indent=4))


async def main(
    *,
    history_thread_id: str | None = None,
    resume_thread_id: str | None = None,
    pause_after_first_pass: bool = False,
) -> None:
    """Run or inspect a single local investigation using PostgreSQL checkpoints."""
    from app.main import app
    from app.graphs.checkpoint_store import open_checkpoint_store

    if sum(
        (
            history_thread_id is not None,
            resume_thread_id is not None,
            pause_after_first_pass,
        )
    ) > 1:
        raise ValueError("Choose only one checkpoint operation")

    # A new investigation always receives a NEW thread ID.
    # Reusing a completed thread with fresh input would reuse its reducer state.
    thread_id = history_thread_id or resume_thread_id or str(uuid4())
    config = checkpoint_config(thread_id)
    print(f"Thread ID: {thread_id}", flush=True)

    async with app.router.lifespan_context(app):
        rag_chain = getattr(app.state, "rag_chain", None)

        if not isinstance(rag_chain, RAGChain):
            raise RuntimeError(
                "Expected an initialized RAGChain at app.state.rag_chain. "
                "Check dependency registration in main.py."
            )

        # Table setup is intentionally handled by scripts.initialize_checkpoints.
        async with open_checkpoint_store() as checkpointer:
            graph = build_bounded_incident_triage_graph(
                chat_model=rag_chain.chat_model,
                rag_chain=rag_chain,
                tool_executor=ToolExecutor(),
                checkpointer=checkpointer,
            )

            if history_thread_id is not None:
                await show_checkpoint_history(graph, config)
                return

            started = perf_counter()

            if resume_thread_id is not None:
                snapshot = await graph.aget_state(config)
                saved_id = snapshot.config.get("configurable", {}).get(
                    "checkpoint_id"
                )

                if not saved_id:
                    raise ValueError(
                        "No stored workflow found for this thread ID"
                    )

                if not snapshot.next:
                    print("No pending nodes; nothing to resume.")
                    return

                if any(task.interrupts for task in snapshot.tasks):
                    raise RuntimeError(
                        "A human input interrupt is pending. "
                        "Resume through an explicit approval workflow."
                    )

                # Resume the pending work; do not inject the original input.
                result = await graph.ainvoke(
                    None,
                    config=config,
                    durability="sync",
                )

            else:
                payload = {
                    "question": "Investigate an FX booking timeout.",
                    "service_name": "payment-service",
                    "environment": "production",
                }
                result = await graph.ainvoke(
                    payload,
                    config=config,
                    durability="sync",
                    interrupt_after=(
                        ["record_initial_attempts"]
                        if pause_after_first_pass else None
                    ),
                )

            snapshot = await graph.aget_state(config)

            if snapshot.next:
                print("Workflow paused; pending nodes:", list(snapshot.next))
                print("Resume with --resume", thread_id)
            else:
                print("Workflow execution has no pending nodes.")

            print(json.dumps(result, indent=4))
            print(
                f"Run latency: {(perf_counter() - started) * 1000:.2f} ms"
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Bounded read-only incident investigation with checkpoints"
    )

    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--verify",
        action="store_true",
        help="Run original retry checks without a checkpointer",
    )
    options.add_argument(
        "--verify-checkpoints",
        action="store_true",
        help="Run retry and pause/resume checks with an in-memory checkpointer",
    )
    options.add_argument(
        "--pause-after-first-pass",
        action="store_true",
        help="Start a new thread and pause after recording its initial attempts",
    )
    options.add_argument(
        "--history",
        metavar="THREAD_ID",
        type=UUID,
        help="Inspect persisted checkpoint headers without executing graph nodes",
    )
    options.add_argument(
        "--resume",
        metavar="THREAD_ID",
        type=UUID,
        help="Resume pending execution for an existing thread",
    )
    args = parser.parse_args()

    if args.verify:
        asyncio.run(verify_retries())
    elif args.verify_checkpoints:
        asyncio.run(verify_retries(checkpointed=True))
    else:
        asyncio.run(
            main(
                history_thread_id=str(args.history) if args.history else None,
                resume_thread_id=str(args.resume) if args.resume else None,
                pause_after_first_pass=args.pause_after_first_pass,
            )
        )
