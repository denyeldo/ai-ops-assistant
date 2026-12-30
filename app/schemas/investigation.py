"""REST API contracts for checkpointed incident investigations."""

from typing import Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


InvestigationEnvironment = Literal[
    "development",
    "test",
    "staging",
    "production",
]


ReadOnlyToolName = Literal[
    "get_service_health",
    "get_recent_errors",
]


InvestigationStatus = Literal[
    "PENDING",
    "WAITING_FOR_INPUT",
    "COMPLETED",
    "FAILED",
    "INCOMPLETE",
]


# -----------------------------------------------------------
# Request DTO
# -----------------------------------------------------------

class InvestigationStartRequest(BaseModel):
    """Caller-controlled input, separate from the internal graph state."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Incident symptom or investigation question",
    )

    service_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Service being investigated",
    )

    environment: InvestigationEnvironment | None = Field(
        default=None,
        description="Environment in which the incident occurred",
    )

    tool_options: dict[ReadOnlyToolName, dict[str, Any]] = Field(
        default_factory=dict,
        description="Optional arguments for approved read-only tools",
    )

    pause_after_first_pass: bool = Field(
        default=False,
        description="Pause at the checkpoint after initial evidence collection",
    )

    @field_validator("tool_options")
    @classmethod
    def validate_tool_scope(
        cls,
        options: dict[ReadOnlyToolName, dict[str, Any]],
    ) -> dict[ReadOnlyToolName, dict[str, Any]]:

        for arguments in options.values():

            if {"service_name", "environment"}.intersection(arguments):

                raise ValueError(
                    "Tool options cannot override investigation scope"
                )

        # Individual tool argument schemas are enforced by ToolExecutor.
        return options

    def to_graph_input(self) -> dict[str, Any]:
        """Pass only fields accepted by ParallelIncidentInput."""

        return self.model_dump(
            exclude={"pause_after_first_pass"},
            mode="python",
        )


# -----------------------------------------------------------
# Checkpoint response DTO
# -----------------------------------------------------------

class InvestigationCheckpointResponse(BaseModel):
    """Public checkpoint summary; no raw task or channel state."""

    model_config = ConfigDict(
        from_attributes=True,
        extra="forbid",
    )

    thread_id: UUID

    checkpoint_id: str = Field(min_length=1)

    status: InvestigationStatus

    created_at: str | None = None

    step: int | None = None

    pending_nodes: list[str]

    retry_count: int | None = Field(
        default=None,
        ge=0,
    )

    evidence_status: str | None = None

    termination_reason: str | None = None


# -----------------------------------------------------------
# Current investigation response DTO
# -----------------------------------------------------------

class InvestigationResponse(InvestigationCheckpointResponse):
    """Current checkpoint, with a final result only after completion."""

    result: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_result_status(self) -> "InvestigationResponse":

        if self.status == "COMPLETED":

            if not self.result:

                raise ValueError(
                    "Completed investigations require a final result"
                )

        elif self.result is not None:

            raise ValueError(
                "Only completed investigations may contain a final result"
            )

        # Result fields have already been selected by the service.
        # This DTO validates the lifecycle contract, not the truth of
        # the underlying evidence.
        return self


# -----------------------------------------------------------
# History response DTO
# -----------------------------------------------------------

class InvestigationHistoryResponse(BaseModel):
    """Bounded list of checkpoint summaries for a single investigation."""

    model_config = ConfigDict(
        extra="forbid",
    )

    thread_id: UUID

    checkpoints: list[InvestigationCheckpointResponse] = Field(
        min_length=1,
        max_length=100,
    )

    @model_validator(mode="after")
    def validate_history_scope(self) -> "InvestigationHistoryResponse":

        if any(
            checkpoint.thread_id != self.thread_id
            for checkpoint in self.checkpoints
        ):

            raise ValueError(
                "All checkpoints must belong to the requested investigation"
            )

        return self


# -----------------------------------------------------------
# Error detail DTO
# -----------------------------------------------------------

class InvestigationErrorDetail(BaseModel):
    """Safe error information for HTTPException.detail."""

    model_config = ConfigDict(extra="forbid")

    error_code: str

    message: str

    thread_id: UUID | None = None
