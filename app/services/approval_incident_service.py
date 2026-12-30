"""Lesson 9.7.7: local advisory approval workflow service.

Status reads never expose a draft. The separate review method deliberately
returns the proposal to the reviewer. It must be authorization-protected
before real deployment.

Use a dedicated checkpoint store (separate PostgreSQL schema) for this graph
when integrating it alongside the legacy investigation endpoints. A workflow
marker detects incompatible checkpoints; it is not an authorization boundary.
"""

import logging

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, ConfigDict

from app.graphs.approval_incident_triage_graph import (
    APPROVAL_WORKFLOW_KIND,
    approval_checkpoint_config,
)
from app.graphs.approval_nodes import validate_approval_decision
from app.schemas.approval import (
    ApprovalDecisionRecord,
    ApprovalDecisionRequest,
    ApprovalEvidenceStatus,
    ApprovalRequest,
    ApprovalResponse,
    ApprovalStatus,
)
from app.schemas.investigation import InvestigationStartRequest


logger = logging.getLogger(__name__)

ApprovalWorkflowStatus = Literal[
    "PENDING",
    "WAITING_FOR_INPUT",
    "COMPLETED",
    "FAILED",
    "INCOMPLETE",
]

INPUT_FIELDS = frozenset({
    "question",
    "service_name",
    "environment",
    "tool_options",
})


# -----------------------------------------------------------
# Service errors
# -----------------------------------------------------------

class ApprovalWorkflowError(RuntimeError):

    def __init__(self, thread_id: str, message: str):
        self.thread_id = thread_id
        super().__init__(message)


class ApprovalWorkflowNotFoundError(ApprovalWorkflowError):
    pass


class ApprovalWorkflowBusyError(ApprovalWorkflowError):
    pass


class ApprovalWorkflowConflictError(ApprovalWorkflowError):
    pass


class ApprovalWorkflowExecutionError(ApprovalWorkflowError):
    pass


# -----------------------------------------------------------
# General status response: intentionally no draft or raw state
# -----------------------------------------------------------

class ApprovalIncidentView(BaseModel):

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: UUID
    checkpoint_id: str
    status: ApprovalWorkflowStatus

    approval_id: UUID | None = None
    approval_status: ApprovalStatus | None = None
    evidence_status: ApprovalEvidenceStatus | None = None
    released_guidance: str | None = None

    pending_nodes: list[str]
    created_at: str | None = None

    verified_live_data: Literal[False] = False
    actions_executed: Literal[False] = False


# -----------------------------------------------------------
# Approval service
# -----------------------------------------------------------

class ApprovalIncidentService:

    def __init__(self, graph: CompiledStateGraph):

        if graph.checkpointer is None or isinstance(graph.checkpointer, bool):
            raise ValueError("An explicit approval checkpointer is required")

        self.graph = graph

        # Protect concurrent mutations inside one service instance/event loop.
        # This is NOT a multi-worker lock, idempotency store or access control.
        self._active_threads: set[str] = set()

    @contextmanager
    def _claim_thread(self, thread_id: str) -> Iterator[None]:

        if thread_id in self._active_threads:
            raise ApprovalWorkflowBusyError(
                thread_id, "Approval workflow execution is already in progress"
            )

        self._active_threads.add(thread_id)

        try:
            yield
        finally:
            self._active_threads.discard(thread_id)

    @staticmethod
    def _thread_id(thread_id: str | UUID) -> str:
        return str(UUID(str(thread_id)))

    @staticmethod
    def _checkpoint_id(snapshot: StateSnapshot) -> str | None:
        return snapshot.config.get("configurable", {}).get("checkpoint_id")

    @staticmethod
    def _interrupts(snapshot: StateSnapshot) -> tuple:
        return tuple(snapshot.interrupts) or tuple(
            item
            for task in snapshot.tasks
            for item in task.interrupts
        )

    async def _read_snapshot(self, thread_id: str) -> StateSnapshot:

        try:
            return await self.graph.aget_state(
                approval_checkpoint_config(thread_id)
            )
        except Exception as exc:
            raise ApprovalWorkflowExecutionError(
                thread_id, "Could not read the approval checkpoint"
            ) from exc

    async def _load_snapshot(self, thread_id: str) -> StateSnapshot:

        snapshot = await self._read_snapshot(thread_id)
        configurable = snapshot.config.get("configurable", {})

        # No checkpoint or a different workflow: never invoke this graph.
        if (
            not self._checkpoint_id(snapshot)
            or configurable.get("thread_id") != thread_id
            or configurable.get("checkpoint_ns", "") != ""
            or snapshot.values.get("workflow_kind") != APPROVAL_WORKFLOW_KIND
        ):
            raise ApprovalWorkflowNotFoundError(
                thread_id, "Approval investigation not found"
            )

        return snapshot

    async def _invoke(
        self,
        thread_id: str,
        payload: dict[str, Any] | Command,
    ) -> None:

        try:
            await self.graph.ainvoke(
                payload,
                config=approval_checkpoint_config(thread_id),
                durability="sync",
            )
        except Exception as exc:
            # Do not expose provider, database, request or checkpoint contents.
            # The caller can inspect the saved thread after an uncertain outcome.
            logger.warning(
                "Approval execution failed thread_id=%s error_type=%s",
                thread_id, type(exc).__name__,
            )
            raise ApprovalWorkflowExecutionError(
                thread_id, "Approval workflow execution failed; inspect its status"
            ) from exc

    @staticmethod
    def _status(snapshot: StateSnapshot) -> ApprovalWorkflowStatus:

        if any(task.error is not None for task in snapshot.tasks):
            return "FAILED"

        if ApprovalIncidentService._interrupts(snapshot):
            return "WAITING_FOR_INPUT"

        if snapshot.next:
            return "PENDING"

        if snapshot.values.get("approval_status") in {"APPROVED", "REJECTED"}:
            return "COMPLETED"

        return "INCOMPLETE"

    @classmethod
    def _review_response(
        cls,
        thread_id: str,
        snapshot: StateSnapshot,
    ) -> ApprovalResponse:
        """Read and validate a stable pending or completed review."""

        status = cls._status(snapshot)
        values = snapshot.values

        if status not in {"WAITING_FOR_INPUT", "COMPLETED"}:
            raise ApprovalWorkflowConflictError(
                thread_id, "The workflow is not ready for review"
            )

        try:
            if (
                values.get("verified_live_data") is not False
                or values.get("actions_executed") is not False
                or values.get("approval_decision_candidate") is not None
            ):
                raise ValueError("Invalid advisory checkpoint state")

            request = ApprovalRequest.model_validate(values["approval_request"])

            if str(request.thread_id) != thread_id:
                raise ValueError("Approval thread ID mismatch")

            response = ApprovalResponse(
                status=values["approval_status"],
                request=request,
                decision_record=values.get("approval_decision"),
                released_guidance=values.get("released_guidance"),
            )

            if values.get("evidence_status") != request.evidence_status:
                raise ValueError("Approval evidence status mismatch")

            if status == "WAITING_FOR_INPUT":
                interrupts = cls._interrupts(snapshot)

                if (
                    response.status != "PENDING"
                    or tuple(snapshot.next) != ("await_human_approval",)
                    or len(interrupts) != 1
                    or values.get("guidance") != ""
                    or interrupts[0].value != {
                        "type": "APPROVAL_REQUIRED",
                        "request": request.model_dump(mode="json"),
                    }
                ):
                    raise ValueError("Unexpected pending approval checkpoint")

            elif (
                response.status not in {"APPROVED", "REJECTED"}
                or snapshot.next
                or cls._interrupts(snapshot)
                or (
                    response.status == "APPROVED"
                    and values.get("guidance") != response.released_guidance
                )
            ):
                raise ValueError("Unexpected completed approval checkpoint")

            return response

        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            # Includes Pydantic ValidationError; never return its raw payload.
            raise ApprovalWorkflowConflictError(
                thread_id, "Persisted approval state is inconsistent"
            ) from exc

    @classmethod
    def _view(
        cls,
        thread_id: str,
        snapshot: StateSnapshot,
    ) -> ApprovalIncidentView:

        status = cls._status(snapshot)
        review = (
            cls._review_response(thread_id, snapshot)
            if status in {"WAITING_FOR_INPUT", "COMPLETED"}
            else None
        )

        # Explicit allowlist prevents accidental exposure of question, draft,
        # tool data, raw checkpoint state and the internal decision candidate.
        return ApprovalIncidentView(
            thread_id=UUID(thread_id),
            checkpoint_id=cls._checkpoint_id(snapshot),
            status=status,
            approval_id=review.request.approval_id if review else None,
            approval_status=review.status if review else None,
            evidence_status=review.request.evidence_status if review else None,
            released_guidance=(
                review.released_guidance
                if review is not None and review.status == "APPROVED"
                else None
            ),
            pending_nodes=list(snapshot.next),
            created_at=snapshot.created_at,
            verified_live_data=False,
            actions_executed=False,
        )

    async def start(self, payload: dict[str, Any]) -> ApprovalIncidentView:
        """Start a fresh investigation; the server creates its thread ID."""

        if not isinstance(payload, dict) or set(payload) - INPUT_FIELDS:
            raise ValueError("Unsupported approval investigation input fields")

        # Reuse request/scope validation; the static-pause flag is not allowed.
        validated = InvestigationStartRequest.model_validate(payload)

        thread_id = str(uuid4())

        with self._claim_thread(thread_id):
            existing = await self._read_snapshot(thread_id)

            if self._checkpoint_id(existing):
                raise ApprovalWorkflowConflictError(
                    thread_id, "Investigation thread already exists"
                )

            await self._invoke(thread_id, validated.to_graph_input())

            return await self.inspect(thread_id)

    async def inspect(self, thread_id: str | UUID) -> ApprovalIncidentView:
        """General status only. Never return an unapproved proposal."""

        thread_id = self._thread_id(thread_id)

        return self._view(
            thread_id,
            await self._load_snapshot(thread_id),
        )

    async def get_approval(self, thread_id: str | UUID) -> ApprovalResponse:
        """Review/audit view; deliberately contains the original proposal.

        The future HTTP reviewer endpoint must enforce reviewer access.
        This demo has no verified reviewer identity or authentication.
        """

        thread_id = self._thread_id(thread_id)

        return self._review_response(
            thread_id,
            await self._load_snapshot(thread_id),
        )

    async def submit_decision(
        self,
        thread_id: str | UUID,
        decision: ApprovalDecisionRequest,
    ) -> ApprovalIncidentView:
        """Validate the pending request and resume its exact graph thread."""

        thread_id = self._thread_id(thread_id)

        # Reject subclasses/internal records and do not trust constructed
        # Pydantic objects that might have bypassed validation.
        if type(decision) is not ApprovalDecisionRequest:
            raise ValueError("An ApprovalDecisionRequest is required")

        decision = ApprovalDecisionRequest.model_validate(
            decision.model_dump(mode="python")
        )

        with self._claim_thread(thread_id):

            snapshot = await self._load_snapshot(thread_id)

            if self._status(snapshot) != "WAITING_FOR_INPUT":
                raise ApprovalWorkflowConflictError(
                    thread_id, "Workflow is not waiting for a human decision"
                )

            review = self._review_response(thread_id, snapshot)

            if decision.approval_id != review.request.approval_id:
                raise ApprovalWorkflowConflictError(
                    thread_id, "Decision does not match the pending approval ID"
                )

            try:
                record = ApprovalDecisionRecord.from_request(
                    decision,
                    thread_id=UUID(thread_id),
                    decided_at=datetime.now(timezone.utc),
                )
                validate_approval_decision(review.request, record)
            except ValueError as exc:
                raise ApprovalWorkflowConflictError(
                    thread_id, "Decision could not be validated"
                ) from exc

            # Only a server-generated, validated decision is sent to LangGraph.
            await self._invoke(
                thread_id,
                Command(resume=record.model_dump(mode="json")),
            )

            completed = await self._load_snapshot(thread_id)

            if self._status(completed) != "COMPLETED":
                raise ApprovalWorkflowExecutionError(
                    thread_id, "Decision did not finalize; inspect its status"
                )

            final_review = self._review_response(thread_id, completed)

            if (
                final_review.request != review.request
                or final_review.decision_record != record
            ):
                raise ApprovalWorkflowConflictError(
                    thread_id, "Final checkpoint does not match the submitted decision"
                )

            return self._view(thread_id, completed)
