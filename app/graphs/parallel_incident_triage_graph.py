"""Lesson 9.7.4: concurrent branches, state reducers and a fan-in barrier."""

import argparse
import asyncio
import json
import logging

from collections.abc import Awaitable, Callable
from operator import add
from time import perf_counter
from typing import Annotated, Any, Literal
from typing_extensions import NotRequired, TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from app.chains.rag_chain import RAGChain
from app.graphs.incident_triage_graph import route_incident
from app.graphs.llm_incident_triage_graph import (
    LLMIncidentClassifier,
    clarify_incident,
)
from app.graphs.rag_incident_triage_graph import RAGInvestigationNodes
from app.graphs.tool_incident_triage_graph import (
    READ_ONLY_TOOLS,
    ToolIncidentTriageState,
    ToolInvestigationNodes,
    finalize_tool_incident,
    initialize_tool_incident,
)
from app.tools.tool_executor import ToolExecutor


class ParallelIncidentInput(TypedDict):
    """Only accept caller-supplied incident inputs, not investigation results."""

    question: str
    service_name: NotRequired[str | None]
    environment: NotRequired[str | None]
    tool_options: NotRequired[dict[str, dict[str, Any]]]


class ParallelIncidentOutput(ToolIncidentTriageState, total=False):
    """Keep the previous response contract and indicate the execution path."""

    parallel_enabled: bool


class ParallelIncidentState(ParallelIncidentOutput, total=False):
    """Internal accumulator channels, hidden from the public output schema."""

    parallel_tool_results: Annotated[list[dict[str, Any]], add]
    parallel_tool_calls: Annotated[int, add]


def initialize_parallel_incident(state: ParallelIncidentState) -> dict:
    """Reuse the previous input validation and initialize private accumulators."""
    return {
        **initialize_tool_incident(state),
        "parallel_enabled": False,
        "parallel_tool_results": [],
        "parallel_tool_calls": 0,
    }


def route_parallel_investigation(
    state: ParallelIncidentState,
) -> Literal["parallel", "rag_only", "clarify"]:
    """Select the execution plan using classification and explicit scope."""
    if route_incident(state) == "clarify":
        return "clarify"

    if state.get("service_name") and state.get("environment"):
        return "parallel"

    return "rag_only"


def dispatch_parallel(state: ParallelIncidentState) -> dict:
    """The single fan-out node; the graph edges schedule all three branches."""
    return {"parallel_enabled": True}


class ParallelInvestigationNodes:
    """Adapt existing RAG and tool nodes without duplicating their logic."""

    def __init__(
        self,
        rag_nodes: RAGInvestigationNodes,
        tool_nodes: ToolInvestigationNodes,
    ):
        self.rag_nodes = rag_nodes
        self.tool_nodes = tool_nodes

    async def investigate_runbook(self, state: ParallelIncidentState) -> dict:
        """Only this branch writes the RAG-related state fields."""
        route = route_incident(state)

        if route == "fx":
            return await self.rag_nodes.investigate_fx(state)

        if route == "database":
            return await self.rag_nodes.investigate_database(state)

        raise ValueError("Runbook investigation requires a classified incident")

    async def _tool_delta(
        self,
        state: ParallelIncidentState,
        node: Callable[[ToolIncidentTriageState], Awaitable[dict]],
    ) -> dict:
        # Previous sequential nodes return accumulated results. Give each
        # a private empty accumulator, then publish only its new result.
        # This prevents reading another branch's state or double counting.
        local_state = {
            **state,
            "tool_results": [],
            "tool_calls_attempted": 0,
        }

        result = await node(local_state)
        entries = result["tool_results"]
        count = result["tool_calls_attempted"]

        if len(entries) != 1 or count != 1:
            raise ValueError("Expected exactly one tool result and one attempt")

        return {
            "parallel_tool_results": entries,
            "parallel_tool_calls": count,
        }

    async def get_service_health(self, state: ParallelIncidentState) -> dict:
        return await self._tool_delta(
            state,
            self.tool_nodes.get_service_health,
        )

    async def get_recent_errors(self, state: ParallelIncidentState) -> dict:
        return await self._tool_delta(
            state,
            self.tool_nodes.get_recent_errors,
        )


def collect_parallel_results(state: ParallelIncidentState) -> dict:
    """Fan-in barrier: transfer merged results to the existing public fields."""
    entries = state.get("parallel_tool_results", [])
    count = state.get("parallel_tool_calls", 0)

    by_name = {entry["tool_name"]: entry for entry in entries}

    if (
        len(entries) != len(READ_ONLY_TOOLS)
        or set(by_name) != set(READ_ONLY_TOOLS)
        or count != len(READ_ONLY_TOOLS)
    ):
        # An invalid graph update is an orchestration failure, not evidence.
        raise RuntimeError("Incomplete or duplicate parallel tool updates")

    # Reducer order is not a business ordering guarantee. Return results
    # in a stable order, independent of which branch finished first.
    return {
        "tool_results": [by_name[name] for name in READ_ONLY_TOOLS],
        "tool_calls_attempted": count,
    }


def build_parallel_incident_triage_graph(
    chat_model: ChatOllama,
    rag_chain: RAGChain,
    tool_executor: ToolExecutor,
):
    """Compile a stateless, per-invocation concurrent investigation graph."""
    classifier = LLMIncidentClassifier(chat_model)
    nodes = ParallelInvestigationNodes(
        rag_nodes=RAGInvestigationNodes(rag_chain),
        tool_nodes=ToolInvestigationNodes(tool_executor),
    )

    builder = StateGraph(
        ParallelIncidentState,
        input_schema=ParallelIncidentInput,
        output_schema=ParallelIncidentOutput,
    )

    builder.add_node(
        "initialize_incident",
        initialize_parallel_incident,
    )
    builder.add_node("classify_incident", classifier.classify)
    builder.add_node("dispatch_parallel", dispatch_parallel)
    builder.add_node("investigate_runbook", nodes.investigate_runbook)
    builder.add_node("investigate_rag_only", nodes.investigate_runbook)
    builder.add_node("get_service_health", nodes.get_service_health)
    builder.add_node("get_recent_errors", nodes.get_recent_errors)
    builder.add_node("collect_parallel_results", collect_parallel_results)
    builder.add_node("request_clarification", clarify_incident)
    builder.add_node("finalize_response", finalize_tool_incident)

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

    # Fan-out: every independent branch starts from the same state snapshot.
    branch_names = [
        "investigate_runbook",
        "get_service_health",
        "get_recent_errors",
    ]

    for name in branch_names:
        builder.add_edge("dispatch_parallel", name)

    # Fan-in: wait for ALL three branches, not just the first completion.
    builder.add_edge(branch_names, "collect_parallel_results")

    builder.add_edge("collect_parallel_results", "finalize_response")
    builder.add_edge("investigate_rag_only", "finalize_response")
    builder.add_edge("request_clarification", "finalize_response")
    builder.add_edge("finalize_response", END)

    return builder.compile()


async def verify_concurrency() -> None:
    """Run the actual installed LangGraph runtime with mock I/O dependencies."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from app.graphs.llm_incident_triage_graph import IncidentClassification
    from app.tools.tool_executor import ToolExecutionResult

    started: set[str] = set()
    all_started = asyncio.Event()

    async def wait_for_overlap(name: str) -> None:
        started.add(name)

        if len(started) == 3:
            all_started.set()

        # Every branch must begin before any of them can finish.
        await asyncio.wait_for(all_started.wait(), timeout=5)

    async def mock_rag(request):
        await wait_for_overlap("rag")
        return SimpleNamespace(
            status="INSUFFICIENT_CONTEXT",
            answer="Mock runbook retrieval: insufficient evidence.",
            request_id="MOCK-RAG",
            llm_used=False,
            sources=[],
            retrieval=SimpleNamespace(
                model_dump=lambda **kwargs: {"candidate_count": 0}
            ),
        )

    async def mock_tool(tool_name, arguments, request):
        await wait_for_overlap(tool_name)
        return ToolExecutionResult(
            tool_name=tool_name,
            status="SUCCESS",
            latency_ms=0.0,
            data={
                "data_source": "SIMULATED",
                "verified_live_data": False,
            },
        )

    chat_model = Mock()
    chat_model.with_structured_output.return_value = Mock(
        ainvoke=AsyncMock(
            return_value={
                "parsed": IncidentClassification(category="FX_TIMEOUT"),
                "parsing_error": None,
            }
        )
    )

    rag_chain = Mock()
    rag_chain.ask = AsyncMock(side_effect=mock_rag)

    tool_executor = Mock()
    tool_executor.execute = AsyncMock(side_effect=mock_tool)

    graph = build_parallel_incident_triage_graph(
        chat_model=chat_model,
        rag_chain=rag_chain,
        tool_executor=tool_executor,
    )

    case = {
        "question": "Investigate an FX booking timeout.",
        "service_name": "payment-service",
        "environment": "production",
    }

    # Reusing a compiled graph without a checkpointer must isolate requests.
    for _ in range(2):
        started.clear()
        all_started.clear()

        result = await graph.ainvoke(case)

        assert started == {
            "rag", "get_service_health", "get_recent_errors"
        }, started
        assert result["parallel_enabled"] is True
        assert result["rag_status"] == "INSUFFICIENT_CONTEXT"
        assert result["tool_status"] == "SUCCESS"
        assert result["tool_calls_attempted"] == 2
        assert [item["tool_name"] for item in result["tool_results"]] == list(
            READ_ONLY_TOOLS
        )
        assert result["verified_live_data"] is False
        assert result["actions_executed"] is False
        assert "parallel_tool_results" not in result
        assert "parallel_tool_calls" not in result

    print("PASS: all three branches overlapped before completing.")
    print("PASS: reducers preserved exactly two tool results.")
    print("PASS: separate invocations did not accumulate old results.")
    print("PASS: internal reducer channels are absent from the output.")


async def main() -> None:
    """Use actual pgvector RAG and the existing simulated incident tools."""
    from app.main import app

    async with app.router.lifespan_context(app):
        rag_chain = getattr(app.state, "rag_chain", None)

        if not isinstance(rag_chain, RAGChain):
            raise RuntimeError(
                "Expected an initialized RAGChain at app.state.rag_chain. "
                "Check dependency registration in main.py."
            )

        graph = build_parallel_incident_triage_graph(
            chat_model=rag_chain.chat_model,
            rag_chain=rag_chain,
            tool_executor=ToolExecutor(),
        )

        case = {
            "question": "Investigate an FX booking timeout.",
            "service_name": "payment-service",
            "environment": "production",
        }

        started = perf_counter()
        result = await graph.ainvoke(case)
        elapsed_ms = (perf_counter() - started) * 1000

        print(json.dumps(result, indent=4))
        print(f"Total workflow latency: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Parallel LangGraph incident investigation"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify branch overlap and state merging with mocked I/O",
    )
    args = parser.parse_args()

    if args.verify:
        asyncio.run(verify_concurrency())
    else:
        asyncio.run(main())
