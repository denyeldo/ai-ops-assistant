"""Lesson 9.7.7: reuse the bounded investigation as an approval subgraph.

One UUID identifies one investigation. The compiled parent requires a
checkpointer. Approval releases advisory guidance only; no operational
action is authorized or executed by this graph.
"""

import asyncio

from datetime import datetime, timezone
from typing import Literal
from typing_extensions import TypedDict
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.chains.rag_chain import RAGChain
from app.graphs.approval_nodes import (
    ApprovalOutputFields,
    ApprovalStateError,
    ApprovalStateFields,
    await_human_approval,
    prepare_approval,
    reject_recommendation,
    release_recommendation,
    route_approval_decision,
)
from app.graphs.bounded_incident_triage_graph import (
    BoundedIncidentOutput,
    GRAPH_RECURSION_LIMIT,
    build_bounded_incident_triage_graph,
    checkpoint_config,
)
from app.graphs.parallel_incident_triage_graph import ParallelIncidentInput
from app.tools.tool_executor import ToolExecutor


APPROVAL_WORKFLOW_KIND = "APPROVAL_INCIDENT_V1"

# Preserve the existing retry budget. Reserve extra graph steps for the
# parent initialization, approval preparation, interruption and finalization.
APPROVAL_GRAPH_RECURSION_LIMIT = GRAPH_RECURSION_LIMIT + 8


class ApprovalWorkflowFields(TypedDict, total=False):
    """Server-controlled marker identifying the persisted workflow type."""

    workflow_kind: Literal["APPROVAL_INCIDENT_V1"]


class ApprovalIncidentOutput(
    BoundedIncidentOutput,
    ApprovalOutputFields,
    ApprovalWorkflowFields,
    total=False,
):
    """Declared graph output, not an authorization-filtered HTTP response."""


class ApprovalIncidentState(
    BoundedIncidentOutput,
    ApprovalStateFields,
    ApprovalWorkflowFields,
    total=False,
):
    """Full parent state, including the private decision candidate."""


def approval_checkpoint_config(thread_id: str) -> RunnableConfig:
    """Keep the same UUID on every resume; use the parent recursion limit."""

    config = checkpoint_config(thread_id)
    config["recursion_limit"] = APPROVAL_GRAPH_RECURSION_LIMIT

    return config


def initialize_approval_workflow(
    state: ApprovalIncidentState,
    config: RunnableConfig,
) -> dict:
    """Initialize a new workflow, not a previously started investigation."""

    configurable = config.get("configurable") or {}

    try:
        UUID(str(configurable.get("thread_id")))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ApprovalStateError(
            "A valid investigation thread ID is required"
        ) from exc

    # Defense in depth. The service must also check workflow ownership and
    # existence BEFORE invoking a graph, because input can modify a thread.
    if any(
        state.get(key) is not None
        for key in (
            "workflow_kind",
            "approval_status",
            "approval_request",
            "normalized_question",
            "evidence_status",
        )
    ):
        raise ApprovalStateError(
            "Start requires a new investigation thread"
        )

    return {
        "workflow_kind": APPROVAL_WORKFLOW_KIND,
    }


def build_approval_incident_triage_graph(
    chat_model: ChatOllama,
    rag_chain: RAGChain,
    tool_executor: ToolExecutor,
    *,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    """Compile the parent graph using an explicit durable checkpoint store.

    A memory saver is acceptable for the isolated smoke test only.
    Production HTTP calls should use the existing PostgreSQL saver.
    """

    if checkpointer is None or isinstance(checkpointer, bool):
        raise ValueError(
            "An explicit parent checkpointer is required for human approval"
        )

    # None here is deliberate: the subgraph inherits the parent's saver.
    # We reuse the original bounded retry implementation unchanged.
    bounded_investigation = build_bounded_incident_triage_graph(
        chat_model=chat_model,
        rag_chain=rag_chain,
        tool_executor=tool_executor,
        checkpointer=None,
    )

    builder = StateGraph(
        ApprovalIncidentState,
        input_schema=ParallelIncidentInput,
        output_schema=ApprovalIncidentOutput,
    )

    # Add the existing compiled graph directly as a node.
    builder.add_node("initialize_approval", initialize_approval_workflow)
    builder.add_node("bounded_investigation", bounded_investigation)
    builder.add_node("prepare_approval", prepare_approval)
    builder.add_node("await_human_approval", await_human_approval)
    builder.add_node("release_recommendation", release_recommendation)
    builder.add_node("reject_recommendation", reject_recommendation)

    builder.add_edge(START, "initialize_approval")
    builder.add_edge("initialize_approval", "bounded_investigation")
    builder.add_edge("bounded_investigation", "prepare_approval")
    builder.add_edge("prepare_approval", "await_human_approval")

    builder.add_conditional_edges(
        "await_human_approval",
        route_approval_decision,
        {
            "release_recommendation": "release_recommendation",
            "reject_recommendation": "reject_recommendation",
        },
    )

    builder.add_edge("release_recommendation", END)
    builder.add_edge("reject_recommendation", END)

    return builder.compile(checkpointer=checkpointer)


# -----------------------------------------------------------
# Standalone smoke test: real LangGraph, simulated dependencies
# -----------------------------------------------------------

async def verify_approval_workflow() -> None:
    """Verify both terminal paths with no Ollama or PostgreSQL connections."""

    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from app.graphs.approval_nodes import validate_approval_decision
    from app.graphs.llm_incident_triage_graph import IncidentClassification
    from app.schemas.approval import (
        ApprovalDecisionRecord,
        ApprovalDecisionRequest,
        ApprovalRequest,
        ApprovalResponse,
    )
    from app.tools.tool_executor import ToolExecutionResult

    saver = InMemorySaver()  # Test-only: cannot survive process restart.

    for decision in ("APPROVE", "REJECT"):

        model = Mock()
        classifier = AsyncMock(
            return_value={
                "parsed": IncidentClassification(category="FX_TIMEOUT"),
                "parsing_error": None,
            }
        )
        model.with_structured_output.return_value = Mock(ainvoke=classifier)

        rag_chain = Mock(
            ask=AsyncMock(
                return_value=SimpleNamespace(
                    status="ANSWERED",
                    answer="Verify the original FX booking state. [S1]",
                    request_id="MOCK-RAG",
                    llm_used=True,
                    sources=[
                        SimpleNamespace(
                            model_dump=lambda **kwargs: {
                                "source_id": "S1",
                                "document_id": "fx-timeout-runbook",
                                "excerpt": "Verify the original FX booking state.",
                            }
                        )
                    ],
                    retrieval=SimpleNamespace(
                        model_dump=lambda **kwargs: {"candidate_count": 1}
                    ),
                )
            )
        )

        async def simulated_tool(tool_name, arguments, request):
            return ToolExecutionResult(
                tool_name=tool_name,
                status="SUCCESS",
                latency_ms=0.0,
                data={
                    "data_source": "SIMULATED",
                    "verified_live_data": False,
                },
            )

        executor = Mock(execute=AsyncMock(side_effect=simulated_tool))

        def build():
            return build_approval_incident_triage_graph(
                chat_model=model,
                rag_chain=rag_chain,
                tool_executor=executor,
                checkpointer=saver,
            )

        if decision == "APPROVE":
            try:
                build_approval_incident_triage_graph(
                    model, rag_chain, executor, checkpointer=None,
                )
            except ValueError:
                print("PASS: explicit checkpointer required")
            else:
                raise AssertionError("Missing checkpointer was accepted")

        graph = build()
        config = approval_checkpoint_config(str(uuid4()))

        await graph.ainvoke(
            {
                "question": "Investigate an FX booking timeout.",
                "service_name": "payment-service",
                "environment": "production",
            },
            config=config,
            durability="sync",
        )

        snapshot = await graph.aget_state(config)

        assert snapshot.next == ("await_human_approval",)
        assert snapshot.values["workflow_kind"] == APPROVAL_WORKFLOW_KIND
        assert snapshot.values["approval_status"] == "PENDING"
        assert snapshot.values["guidance"] == ""
        assert snapshot.values["released_guidance"] is None
        assert snapshot.values["evidence_status"] == "COMPLETE"
        assert snapshot.values["retry_count"] == 0

        interrupts = snapshot.interrupts or tuple(
            item for task in snapshot.tasks for item in task.interrupts
        )
        assert len(interrupts) == 1
        request = ApprovalRequest.model_validate(
            snapshot.values["approval_request"]
        )
        assert interrupts[0].value == {
            "type": "APPROVAL_REQUIRED",
            "request": request.model_dump(mode="json"),
        }
        assert request.thread_id == UUID(config["configurable"]["thread_id"])
        assert classifier.await_count == 1
        assert rag_chain.ask.await_count == 1
        assert executor.execute.await_count == 2

        print(f"PASS: {decision} case paused with persisted approval request")

        record = ApprovalDecisionRecord.from_request(
            ApprovalDecisionRequest(
                approval_id=request.approval_id,
                decision=decision,
                reviewer_label="Smoke test reviewer",
                reason="Reviewed the simulated investigation.",
            ),
            thread_id=request.thread_id,
            decided_at=datetime.now(timezone.utc),
        )

        validate_approval_decision(request, record)

        # Rebuild the graph with the SAME saver to test resuming
        # persisted state, not an in-process Python continuation.
        graph = build()

        result = await graph.ainvoke(
            Command(resume=record.model_dump(mode="json")),
            config=config,
            durability="sync",
        )

        completed = await graph.aget_state(config)
        expected_status = "APPROVED" if decision == "APPROVE" else "REJECTED"

        assert not completed.next
        assert not completed.interrupts
        assert completed.values["approval_status"] == expected_status
        assert completed.values["approval_decision_candidate"] is None
        assert "approval_decision_candidate" not in result

        response = ApprovalResponse(
            status=completed.values["approval_status"],
            request=completed.values["approval_request"],
            decision_record=completed.values["approval_decision"],
            released_guidance=completed.values["released_guidance"],
        )

        assert response.request == request
        assert response.decision_record == record
        assert result["verified_live_data"] is False
        assert result["actions_executed"] is False
        assert classifier.await_count == 1
        assert rag_chain.ask.await_count == 1
        assert executor.execute.await_count == 2

        if decision == "APPROVE":
            assert response.released_guidance == request.proposed_guidance
            assert result["guidance"] == request.proposed_guidance
        else:
            assert response.released_guidance is None
            assert request.proposed_guidance not in result["guidance"]

        print(f"PASS: {expected_status}; investigation was not executed again")

    print("Approval workflow smoke tests passed")


if __name__ == "__main__":
    asyncio.run(verify_approval_workflow())
