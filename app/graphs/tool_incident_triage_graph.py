"""Lesson 9.7.3 part 2: scoped, read-only tools in a RAG/LangGraph workflow."""

import asyncio
import json
import logging

from time import perf_counter
from typing import Any, Literal
from typing_extensions import NotRequired

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from app.chains.rag_chain import RAGChain
from app.graphs.incident_triage_graph import route_incident
from app.graphs.llm_incident_triage_graph import (
    LLMIncidentClassifier,
    clarify_incident,
)
from app.graphs.rag_incident_triage_graph import (
    RAGIncidentTriageState,
    RAGInvestigationNodes,
    finalize_rag_incident,
    initialize_incident,
)
from app.schemas.chat import ChatRequest
from app.tools.tool_executor import ToolExecutionResult, ToolExecutor


logger = logging.getLogger(__name__)

READ_ONLY_TOOLS = ("get_service_health", "get_recent_errors")

ToolInvestigationStatus = Literal[
    "NOT_RUN",
    "SKIPPED_MISSING_SCOPE",
    "SUCCESS",
    "PARTIAL",
    "FAILED",
]


class ToolIncidentTriageState(RAGIncidentTriageState):
    """Add explicitly supplied scope and serializable tool execution results."""

    service_name: NotRequired[str | None]
    environment: NotRequired[str | None]

    # Optional tool-specific arguments, e.g. a limit if supported by schema.
    # They can never override service_name or environment.
    tool_options: NotRequired[dict[str, dict[str, Any]]]

    tool_status: NotRequired[ToolInvestigationStatus]
    tool_results: NotRequired[list[dict[str, Any]]]
    tool_calls_attempted: NotRequired[int]


def build_scope_request(state: ToolIncidentTriageState) -> ChatRequest:
    """Use the same validated request contract that ToolExecutor expects."""
    return ChatRequest(
        message=state["question"].strip(),
        service_name=state.get("service_name"),
        environment=state.get("environment"),
    )


def validate_tool_options(
    options: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Only allow known tools; prevent options from changing the scope."""
    if not isinstance(options, dict):
        raise ValueError("tool_options must be a dictionary")

    validated = {}

    for name, arguments in options.items():
        if name not in READ_ONLY_TOOLS:
            raise ValueError("Unsupported read-only tool")

        if not isinstance(arguments, dict):
            raise ValueError("Tool options must be a dictionary")

        if {"service_name", "environment"}.intersection(arguments):
            raise ValueError("Tool options cannot override investigation scope")

        # ToolExecutor validates the remaining values using args_schema.
        validated[name] = dict(arguments)

    return validated


def initialize_tool_incident(state: ToolIncidentTriageState) -> dict:
    """Validate input and reset all investigation output fields before I/O."""
    rag_state = initialize_incident(state)
    request = build_scope_request(state)
    options = validate_tool_options(state.get("tool_options", {}))

    return {
        **rag_state,
        "service_name": request.service_name,
        "environment": request.environment,
        "tool_options": options,
        "tool_status": "NOT_RUN",
        "tool_results": [],
        "tool_calls_attempted": 0,
        "verified_live_data": False,
        "actions_executed": False,
    }


def route_after_rag(
    state: ToolIncidentTriageState,
) -> Literal["tools", "finalize"]:
    """Do not execute tools when the request lacks explicit scope."""
    if state.get("service_name") and state.get("environment"):
        return "tools"

    return "finalize"


class ToolInvestigationNodes:
    """Adapter over the existing ToolExecutor, not a new tool executor."""

    def __init__(self, tool_executor: ToolExecutor):
        self.tool_executor = tool_executor

    async def _execute(
        self,
        state: ToolIncidentTriageState,
        tool_name: Literal["get_service_health", "get_recent_errors"],
    ) -> dict:
        if tool_name not in READ_ONLY_TOOLS:
            raise ValueError("Unsupported read-only tool")

        # Only explicit, validated request scope is used for tool arguments.
        # The LLM never fills in or changes these values.
        request = build_scope_request(state)

        if not request.service_name or not request.environment:
            raise ValueError("Tool investigation requires explicit scope")

        # Apply scope last, so tool-specific options cannot override it.
        arguments = {
            **state.get("tool_options", {}).get(tool_name, {}),
            "service_name": request.service_name,
            "environment": request.environment,
        }

        started = perf_counter()

        try:
            result = await self.tool_executor.execute(
                tool_name=tool_name,
                arguments=arguments,
                request=request,
            )

            if not isinstance(result, ToolExecutionResult):
                raise ValueError("Unexpected tool execution result")

            if result.tool_name != tool_name or result.status not in {
                "SUCCESS", "REJECTED", "ERROR"
            }:
                raise ValueError("Unexpected tool result identity or status")

            # In addition to the executor's validation, never record a
            # successful result as live evidence in this simulated workflow.
            if result.status == "SUCCESS":
                if (
                    not isinstance(result.data, dict)
                    or result.data.get("data_source") != "SIMULATED"
                    or result.data.get("verified_live_data") is not False
                ):
                    raise ValueError("Invalid simulated tool evidence")
            elif result.data is not None:
                raise ValueError("Failed tool execution must not carry evidence")

            recorded = result.to_dict()

            # Ensure future checkpoint serialization can use this payload.
            json.dumps(recorded, allow_nan=False)

        except Exception as exc:
            logger.warning(
                "Read-only tool invocation failed: tool=%s error=%s",
                tool_name,
                type(exc).__name__,
            )
            recorded = ToolExecutionResult(
                tool_name=tool_name,
                status="ERROR",
                latency_ms=round((perf_counter() - started) * 1000, 2),
                error_code="TOOL_EXECUTION_FAILED",
            ).to_dict()

        # Sequential nodes accumulate results without mutating the old list.
        # Parallel nodes will require a reducer in the next lesson.
        return {
            "tool_results": [
                *state.get("tool_results", []),
                recorded,
            ],
            "tool_calls_attempted": state.get("tool_calls_attempted", 0) + 1,
        }

    async def get_service_health(
        self,
        state: ToolIncidentTriageState,
    ) -> dict:
        return await self._execute(state, "get_service_health")

    async def get_recent_errors(
        self,
        state: ToolIncidentTriageState,
    ) -> dict:
        return await self._execute(state, "get_recent_errors")


def finalize_tool_incident(state: ToolIncidentTriageState) -> dict:
    """Summarize tool outcomes while preserving grounded RAG guidance."""
    result = finalize_rag_incident(state)
    tool_results = state.get("tool_results", [])

    if not tool_results:
        if state.get("rag_attempted") and not (
            state.get("service_name") and state.get("environment")
        ):
            status: ToolInvestigationStatus = "SKIPPED_MISSING_SCOPE"
            notice = (
                "Tool investigation skipped: provide an explicit affected "
                "service and environment."
            )
        else:
            status = "NOT_RUN"
            notice = "No tool investigation was performed."
    else:
        successful = sum(
            entry["status"] == "SUCCESS" for entry in tool_results
        )

        if successful == len(READ_ONLY_TOOLS) and len(tool_results) == len(
            READ_ONLY_TOOLS
        ):
            status = "SUCCESS"
        elif successful:
            status = "PARTIAL"
        else:
            status = "FAILED"

        notice = (
            f"Read-only tool investigation: {successful}/"
            f"{len(READ_ONLY_TOOLS)} successful. "
            "All successful tool outputs are SIMULATED, "
            "not verified live service data. See tool_results for "
            "execution outcomes. No remediation was executed."
        )

    return {
        **result,
        "tool_status": status,
        "guidance": result["guidance"] + "\n\n" + notice,
    }


def build_tool_incident_triage_graph(
    chat_model: ChatOllama,
    rag_chain: RAGChain,
    tool_executor: ToolExecutor,
):
    """Compile the graph with the existing application dependencies."""
    classifier = LLMIncidentClassifier(chat_model)
    rag_nodes = RAGInvestigationNodes(rag_chain)
    tool_nodes = ToolInvestigationNodes(tool_executor)

    builder = StateGraph(ToolIncidentTriageState)

    builder.add_node("initialize_incident", initialize_tool_incident)
    builder.add_node("classify_incident", classifier.classify)
    builder.add_node("investigate_fx", rag_nodes.investigate_fx)
    builder.add_node("investigate_database", rag_nodes.investigate_database)
    builder.add_node("request_clarification", clarify_incident)
    builder.add_node("get_service_health", tool_nodes.get_service_health)
    builder.add_node("get_recent_errors", tool_nodes.get_recent_errors)
    builder.add_node("finalize_response", finalize_tool_incident)

    builder.add_edge(START, "initialize_incident")
    builder.add_edge("initialize_incident", "classify_incident")

    builder.add_conditional_edges(
        "classify_incident",
        route_incident,
        {
            "fx": "investigate_fx",
            "database": "investigate_database",
            "clarify": "request_clarification",
        },
    )

    for rag_node in ("investigate_fx", "investigate_database"):
        builder.add_conditional_edges(
            rag_node,
            route_after_rag,
            {
                "tools": "get_service_health",
                "finalize": "finalize_response",
            },
        )

    builder.add_edge("get_service_health", "get_recent_errors")
    builder.add_edge("get_recent_errors", "finalize_response")
    builder.add_edge("request_clarification", "finalize_response")
    builder.add_edge("finalize_response", END)

    return builder.compile()


async def main() -> None:
    """Exercise the actual RAG chain and the existing simulated tools."""
    from app.main import app

    async with app.router.lifespan_context(app):
        rag_chain = getattr(app.state, "rag_chain", None)

        if not isinstance(rag_chain, RAGChain):
            raise RuntimeError(
                "Expected an initialized RAGChain at app.state.rag_chain. "
                "Check dependency registration in main.py."
            )

        # Reuse the executor class and its registry. The provided executor
        # has a parameterless constructor and does not own a connection pool.
        tool_executor = ToolExecutor()

        print("Available tools:", tool_executor.available_tools())

        # Show the actual schemas instead of assuming tool-specific fields.
        for name in READ_ONLY_TOOLS:
            selected_tool = tool_executor.tool_registry.get(name)

            if selected_tool is not None:
                schema = selected_tool.args_schema.model_json_schema()
                extra_required = sorted(
                    set(schema.get("required", []))
                    - {"service_name", "environment"}
                )
                if extra_required:
                    print(
                        f"{name}: additional required arguments "
                        f"{extra_required}; provide them through tool_options."
                    )

        graph = build_tool_incident_triage_graph(
            chat_model=rag_chain.chat_model,
            rag_chain=rag_chain,
            tool_executor=tool_executor,
        )

        cases = (
            {
                "question": "Investigate an FX booking timeout.",
                "service_name": "payment-service",
                "environment": "production",
            },
            {
                "question": "Investigate a PostgreSQL connection timeout.",
                "service_name": "payment-service",
                "environment": "production",
            },
            {
                "question": "Investigate a PostgreSQL connection timeout.",
            },
            {
                "question": "Something is not working.",
                "service_name": "payment-service",
                "environment": "production",
            },
        )

        for case in cases:
            response = await graph.ainvoke(case)
            print(json.dumps(response, indent=4))
            print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
