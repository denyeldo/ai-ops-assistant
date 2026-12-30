"""Service layer for starting, inspecting and resuming local investigations."""

import logging

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Literal
from uuid import UUID, uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot
from pydantic import BaseModel

from app.graphs.bounded_incident_triage_graph import (
    BoundedIncidentOutput,
    checkpoint_config,
)
from app.graphs.parallel_incident_triage_graph import ParallelIncidentInput


logger = logging.getLogger(__name__)

WorkflowStatus = Literal[
    "PENDING",
    "WAITING_FOR_INPUT",
    "COMPLETED",
    "FAILED",
    "INCOMPLETE",
]

PUBLIC_OUTPUT_FIELDS = frozenset(BoundedIncidentOutput.__annotations__)
INPUT_FIELDS = frozenset(ParallelIncidentInput.__annotations__)

MAX_HISTORY_LIMIT = 100


class InvestigationServiceError(RuntimeError):

    def __init__(
        self,
        thread_id: str,
        message: str,
    ):

        self.thread_id = thread_id
        super().__init__(f"{message} (thread_id={thread_id})")


class InvestigationNotFoundError(InvestigationServiceError):
    pass


class InvestigationBusyError(InvestigationServiceError):
    pass


class InvestigationNotResumableError(InvestigationServiceError):
    pass


class HumanInputRequiredError(InvestigationNotResumableError):
    pass


class InvestigationExecutionError(InvestigationServiceError):
    pass


class CheckpointSummary(BaseModel):

    thread_id: str
    checkpoint_id: str
    status: WorkflowStatus

    created_at: str | None = None
    step: int | None = None

    pending_nodes: list[str]
    retry_count: int | None = None
    evidence_status: str | None = None
    termination_reason: str | None = None


class InvestigationView(CheckpointSummary):

    # Only expose the graph's declared output fields on completion.
    result: dict[str, Any] | None = None


class CheckpointedIncidentService:

    def __init__(
        self,
        graph: CompiledStateGraph,
    ):

        if graph.checkpointer is None or isinstance(
            graph.checkpointer,
            bool,
        ):

            raise ValueError(
                "A compiled graph with an explicit checkpointer is required"
            )

        self.graph = graph

        # Local, single-event-loop execution guard.
        # This is not a distributed lock or an authorization check.
        self._active_threads: set[str] = set()

    @contextmanager
    def _claim_thread(
        self,
        thread_id: str,
    ) -> Iterator[None]:

        if thread_id in self._active_threads:

            raise InvestigationBusyError(
                thread_id,
                "Investigation execution is already in progress",
            )

        self._active_threads.add(thread_id)

        try:

            yield

        finally:

            self._active_threads.discard(thread_id)

    @staticmethod
    def _thread_id(
        thread_id: str,
    ) -> str:

        return str(UUID(thread_id))

    @staticmethod
    def _status(
        snapshot: StateSnapshot,
    ) -> WorkflowStatus:

        if snapshot.interrupts or any(
            task.interrupts for task in snapshot.tasks
        ):

            return "WAITING_FOR_INPUT"

        if any(
            task.error is not None for task in snapshot.tasks
        ):

            return "FAILED"

        if snapshot.next:

            return "PENDING"

        # No scheduled nodes alone does not prove finalization.
        values = snapshot.values

        if (
            values.get("termination_reason") is not None
            and isinstance(values.get("guidance"), str)
            and values["guidance"].strip()
        ):

            return "COMPLETED"

        return "INCOMPLETE"

    @classmethod
    def _summary(
        cls,
        thread_id: str,
        snapshot: StateSnapshot,
    ) -> CheckpointSummary:

        saved_id = snapshot.config.get(
            "configurable", {}
        ).get("checkpoint_id")

        if not saved_id:

            raise InvestigationNotFoundError(
                thread_id,
                "No saved investigation checkpoint found",
            )

        values = snapshot.values

        return CheckpointSummary(
            thread_id=thread_id,
            checkpoint_id=saved_id,
            status=cls._status(snapshot),
            created_at=snapshot.created_at,
            step=(snapshot.metadata or {}).get("step"),
            pending_nodes=list(snapshot.next),
            retry_count=values.get("retry_count"),
            evidence_status=values.get("evidence_status"),
            termination_reason=values.get("termination_reason"),
        )

    @classmethod
    def _view(
        cls,
        thread_id: str,
        snapshot: StateSnapshot,
    ) -> InvestigationView:

        summary = cls._summary(thread_id, snapshot)

        result = None

        if summary.status == "COMPLETED":

            result = deepcopy({
                key: value
                for key, value in snapshot.values.items()
                if key in PUBLIC_OUTPUT_FIELDS
            })

        return InvestigationView(
            **summary.model_dump(),
            result=result,
        )

    async def _execute(
        self,
        thread_id: str,
        payload: ParallelIncidentInput | None,
        *,
        pause_after_first_pass: bool = False,
    ) -> InvestigationView:

        try:

            await self.graph.ainvoke(
                payload,
                config=checkpoint_config(thread_id),
                durability="sync",
                interrupt_after=(
                    ["record_initial_attempts"]
                    if pause_after_first_pass
                    else None
                ),
            )

            return await self.inspect(thread_id)

        except Exception as exc:

            # Preserve the generated thread ID even if graph execution fails.
            # A checkpoint may already exist and allow later inspection.
            raise InvestigationExecutionError(
                thread_id,
                "Investigation execution or checkpoint read failed",
            ) from exc

    async def start(
        self,
        payload: ParallelIncidentInput,
        *,
        pause_after_first_pass: bool = False,
    ) -> InvestigationView:

        if not isinstance(payload, dict):

            raise ValueError("Incident input must be a dictionary")

        if set(payload) - INPUT_FIELDS:

            raise ValueError("Unsupported incident input fields")

        question = payload.get("question")

        if not isinstance(question, str) or not question.strip():

            raise ValueError("A nonempty incident question is required")

        # The graph retains responsibility for request and tool-scope validation.
        thread_id = str(uuid4())

        logger.info(
            "Starting investigation thread_id=%s",
            thread_id,
        )

        with self._claim_thread(thread_id):

            return await self._execute(
                thread_id,
                deepcopy(payload),
                pause_after_first_pass=pause_after_first_pass,
            )

    async def inspect(
        self,
        thread_id: str,
    ) -> InvestigationView:

        thread_id = self._thread_id(thread_id)

        snapshot = await self.graph.aget_state(
            checkpoint_config(thread_id)
        )

        return self._view(
            thread_id,
            snapshot,
        )

    async def resume(
        self,
        thread_id: str,
    ) -> InvestigationView:

        thread_id = self._thread_id(thread_id)

        with self._claim_thread(thread_id):

            current = await self.inspect(thread_id)

            if current.status == "WAITING_FOR_INPUT":

                raise HumanInputRequiredError(
                    thread_id,
                    "An explicit human-input operation is required",
                )

            if current.status == "COMPLETED":

                # Do not re-execute a completed investigation.
                return current

            if not current.pending_nodes:

                raise InvestigationNotResumableError(
                    thread_id,
                    "No pending graph nodes are available to resume",
                )

            logger.info(
                "Resuming investigation thread_id=%s",
                thread_id,
            )

            # None resumes pending execution without replacing the original input.
            return await self._execute(
                thread_id,
                None,
            )

    async def history(
        self,
        thread_id: str,
        *,
        limit: int = 20,
    ) -> list[CheckpointSummary]:

        thread_id = self._thread_id(thread_id)

        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_HISTORY_LIMIT
        ):

            raise ValueError("History limit must be between 1 and 100")

        summaries = []

        async for snapshot in self.graph.aget_state_history(
            checkpoint_config(thread_id),
            limit=limit,
        ):

            summaries.append(
                self._summary(
                    thread_id,
                    snapshot,
                )
            )

        if not summaries:

            raise InvestigationNotFoundError(
                thread_id,
                "No checkpoint history found",
            )

        return summaries
