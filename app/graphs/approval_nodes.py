"""Lesson 9.7.7: deterministic human-in-the-loop approval nodes.

These nodes release advisory guidance only. They cannot execute tools,
authorize infrastructure changes, or verify the reviewer's identity.
"""

from datetime import datetime, timezone
from typing import Any, Literal
from typing_extensions import TypedDict
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.schemas.approval import (
    ApprovalDecisionRecord,
    ApprovalEvidenceStatus,
    ApprovalRequest,
    ApprovalResponse,
    ApprovalStatus,
)


class ApprovalStateError(ValueError):
    """The persisted approval state or decision is inconsistent."""


class ApprovalOutputFields(TypedDict, total=False):
    """Approval fields that may be projected into the workflow response."""

    approval_request: dict[str, Any] | None
    approval_status: ApprovalStatus
    approval_decision: dict[str, Any] | None
    released_guidance: str | None


class ApprovalStateFields(ApprovalOutputFields, total=False):
    """Internal checkpointed fields, including an unfinalized decision."""

    approval_decision_candidate: dict[str, Any] | None


class ApprovalNodeState(ApprovalStateFields, total=False):
    """The subset of graph state consumed and updated by approval nodes."""

    question: str
    guidance: str
    evidence_status: ApprovalEvidenceStatus
    verified_live_data: bool
    actions_executed: bool


ApprovalRoute = Literal[
    "release_recommendation",
    "reject_recommendation",
]


# -----------------------------------------------------------
# Shared validation helpers
# -----------------------------------------------------------

def _thread_id(config: RunnableConfig) -> UUID:

    configurable = config.get("configurable") or {}

    try:
        return UUID(str(configurable.get("thread_id")))

    except (ValueError, TypeError, AttributeError) as exc:
        raise ApprovalStateError(
            "A valid investigation thread ID is required"
        ) from exc


def _require_advisory_flags(state: ApprovalNodeState) -> None:

    if (
        state.get("verified_live_data") is not False
        or state.get("actions_executed") is not False
    ):
        raise ApprovalStateError(
            "Approval requires an advisory-only investigation"
        )


def _pending_request(state: ApprovalNodeState) -> ApprovalRequest:

    _require_advisory_flags(state)

    if state.get("approval_status") != "PENDING":
        raise ApprovalStateError(
            "The investigation is not pending approval"
        )

    if (
        state.get("approval_decision") is not None
        or state.get("released_guidance") is not None
        or state.get("guidance") != ""
    ):
        raise ApprovalStateError(
            "Pending state must not contain released guidance or a final decision"
        )

    raw_request = state.get("approval_request")

    if not isinstance(raw_request, dict):
        raise ApprovalStateError(
            "A persisted approval request is required"
        )

    return ApprovalRequest.model_validate(raw_request)


def _request_for_thread(
    state: ApprovalNodeState,
    config: RunnableConfig,
) -> ApprovalRequest:

    request = _pending_request(state)

    if request.thread_id != _thread_id(config):
        raise ApprovalStateError(
            "Approval request belongs to a different thread"
        )

    return request


def validate_approval_decision(
    request: ApprovalRequest,
    record: ApprovalDecisionRecord,
) -> None:
    """Useful both before graph resumption and inside the approval nodes."""

    if record.thread_id != request.thread_id:
        raise ApprovalStateError(
            "Decision belongs to a different investigation thread"
        )

    if record.approval_id != request.approval_id:
        raise ApprovalStateError(
            "Decision belongs to a different approval request"
        )

    if record.decided_at < request.requested_at:
        raise ApprovalStateError(
            "Decision time cannot precede approval request time"
        )


def _read_candidate(
    state: ApprovalNodeState,
    request: ApprovalRequest,
) -> ApprovalDecisionRecord:

    raw_record = state.get("approval_decision_candidate")

    if not isinstance(raw_record, dict):
        raise ApprovalStateError(
            "A valid decision candidate is required"
        )

    record = ApprovalDecisionRecord.model_validate(raw_record)

    validate_approval_decision(request, record)

    return record


# -----------------------------------------------------------
# Node 1: create the proposal BEFORE the interrupt
# -----------------------------------------------------------

def prepare_approval(
    state: ApprovalNodeState,
    config: RunnableConfig,
) -> ApprovalNodeState:

    _require_advisory_flags(state)

    # Do not overwrite an existing approval, including a terminal one.
    if any(
        state.get(key) is not None
        for key in (
            "approval_request",
            "approval_status",
            "approval_decision",
            "approval_decision_candidate",
            "released_guidance",
        )
    ):
        raise ApprovalStateError(
            "An approval already exists for this investigation"
        )

    request = ApprovalRequest.model_validate(
        {
            "thread_id": _thread_id(config),
            "approval_id": uuid4(),
            "requested_at": datetime.now(timezone.utc),
            "question": state.get("question"),
            "proposed_guidance": state.get("guidance"),
            "evidence_status": state.get("evidence_status"),
            "verified_live_data": False,
            "actions_executed": False,
        }
    )

    return {
        "approval_request": request.model_dump(mode="json"),
        "approval_status": "PENDING",
        "approval_decision": None,
        "approval_decision_candidate": None,
        "released_guidance": None,
        # The proposal is retained in approval_request for the reviewer.
        # It is not the investigation's released recommendation yet.
        "guidance": "",
    }


# -----------------------------------------------------------
# Node 2: pause and accept a server-created decision record
# -----------------------------------------------------------

def await_human_approval(
    state: ApprovalNodeState,
    config: RunnableConfig,
) -> ApprovalNodeState:

    request = _request_for_thread(state, config)

    if state.get("approval_decision_candidate") is not None:
        raise ApprovalStateError(
            "A decision is already awaiting finalization"
        )

    # On the first invocation, interrupt suspends this node.
    # On resume, the node restarts and interrupt returns the resume value.
    # Never generate a new approval ID or timestamp before interrupt().
    # Never swallow the internal interruption exception.
    raw_decision = interrupt(
        {
            "type": "APPROVAL_REQUIRED",
            "request": request.model_dump(mode="json"),
        }
    )

    if not isinstance(raw_decision, dict):
        raise ApprovalStateError(
            "Resume requires a structured decision record"
        )

    record = ApprovalDecisionRecord.model_validate(raw_decision)

    validate_approval_decision(request, record)

    # The decision is persisted separately until a terminal node applies it.
    return {
        "approval_decision_candidate": record.model_dump(mode="json"),
    }


# -----------------------------------------------------------
# Conditional edge: choose the terminal node
# -----------------------------------------------------------

def route_approval_decision(
    state: ApprovalNodeState,
) -> ApprovalRoute:

    request = _pending_request(state)

    record = _read_candidate(state, request)

    if record.decision == "APPROVE":
        return "release_recommendation"

    return "reject_recommendation"


# -----------------------------------------------------------
# Nodes 3 and 4: finalize the decision deterministically
# -----------------------------------------------------------

def _finalize(
    state: ApprovalNodeState,
    config: RunnableConfig,
    *,
    status: Literal["APPROVED", "REJECTED"],
) -> ApprovalNodeState:

    request = _request_for_thread(state, config)

    record = _read_candidate(state, request)

    released_guidance = (
        request.proposed_guidance
        if status == "APPROVED"
        else None
    )

    # The response schema also validates decision/status consistency,
    # matching identifiers, decision time, and exact released guidance.
    response = ApprovalResponse(
        status=status,
        request=request,
        decision_record=record,
        released_guidance=released_guidance,
    )

    return {
        "approval_status": response.status,
        "approval_decision": record.model_dump(mode="json"),
        "released_guidance": response.released_guidance,
        "approval_decision_candidate": None,
        "guidance": (
            response.released_guidance
            if response.released_guidance is not None
            else (
                "The advisory recommendation was rejected. "
                "No operational action was executed."
            )
        ),
        "verified_live_data": False,
        "actions_executed": False,
    }


def release_recommendation(
    state: ApprovalNodeState,
    config: RunnableConfig,
) -> ApprovalNodeState:

    return _finalize(
        state,
        config,
        status="APPROVED",
    )


def reject_recommendation(
    state: ApprovalNodeState,
    config: RunnableConfig,
) -> ApprovalNodeState:

    return _finalize(
        state,
        config,
        status="REJECTED",
    )
