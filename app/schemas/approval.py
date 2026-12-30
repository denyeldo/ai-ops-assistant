"""Lesson 9.7.7: public contracts for advisory-only human approval.

This local demonstration records a self-reported reviewer label, not an
authenticated approval identity. Approval can release advisory guidance
but cannot authorize or execute a banking or infrastructure operation.
"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    model_validator,
)


ApprovalDecision = Literal[
    "APPROVE",
    "REJECT",
]


ApprovalStatus = Literal[
    "PENDING",
    "APPROVED",
    "REJECTED",
]


ApprovalEvidenceStatus = Literal[
    "NEEDS_CLARIFICATION",
    "COMPLETE",
    "RUNBOOK_ONLY",
    "PARTIAL",
    "INSUFFICIENT",
    "UNAVAILABLE",
]


# -----------------------------------------------------------
# Server-generated approval request
# -----------------------------------------------------------

class ApprovalRequest(BaseModel):
    """The exact proposal that the reviewer is being asked to review."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    thread_id: UUID

    approval_id: UUID

    requested_at: AwareDatetime

    question: StrictStr = Field(
        min_length=1,
        max_length=2000,
    )

    proposed_guidance: StrictStr = Field(
        min_length=1,
        max_length=20000,
    )

    evidence_status: ApprovalEvidenceStatus

    approval_scope: Literal["ADVISORY_GUIDANCE_ONLY"] = (
        "ADVISORY_GUIDANCE_ONLY"
    )

    verified_live_data: Literal[False] = False

    actions_executed: Literal[False] = False


# -----------------------------------------------------------
# Client-supplied human decision
# -----------------------------------------------------------

class ApprovalDecisionRequest(BaseModel):
    """Only these fields may be supplied by the review client."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    approval_id: UUID

    decision: ApprovalDecision

    reviewer_label: StrictStr = Field(
        min_length=1,
        max_length=100,
        description=(
            "Self-reported reviewer label; not an authenticated identity"
        ),
    )

    reason: StrictStr = Field(
        min_length=1,
        max_length=1000,
    )


# -----------------------------------------------------------
# Server-generated decision record
# -----------------------------------------------------------

class ApprovalDecisionRecord(ApprovalDecisionRequest):
    """Decision metadata to be saved in the graph checkpoint."""

    thread_id: UUID

    decided_at: AwareDatetime

    reviewer_identity_verified: Literal[False] = False

    @classmethod
    def from_request(
        cls,
        request: ApprovalDecisionRequest,
        *,
        thread_id: UUID,
        decided_at: datetime,
    ) -> "ApprovalDecisionRecord":

        # The service, not the HTTP client, supplies thread and time.
        return cls(
            **request.model_dump(mode="python"),
            thread_id=thread_id,
            decided_at=decided_at,
        )


# -----------------------------------------------------------
# Public approval response
# -----------------------------------------------------------

class ApprovalResponse(BaseModel):
    """Approval state, with released guidance only after approval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    status: ApprovalStatus

    request: ApprovalRequest

    decision_record: ApprovalDecisionRecord | None = None

    released_guidance: StrictStr | None = None

    actions_executed: Literal[False] = False

    verified_live_data: Literal[False] = False

    @model_validator(mode="after")
    def validate_approval_state(self) -> "ApprovalResponse":

        record = self.decision_record

        if self.status == "PENDING":

            if record is not None or self.released_guidance is not None:

                raise ValueError(
                    "Pending approval cannot have a decision or released guidance"
                )

            return self

        if record is None:

            raise ValueError(
                "A terminal approval status requires a decision record"
            )

        if record.thread_id != self.request.thread_id:

            raise ValueError(
                "Decision belongs to a different investigation thread"
            )

        if record.approval_id != self.request.approval_id:

            raise ValueError(
                "Decision belongs to a different approval request"
            )

        if record.decided_at < self.request.requested_at:

            raise ValueError(
                "Decision time cannot precede approval request time"
            )

        if self.status == "APPROVED":

            if record.decision != "APPROVE":

                raise ValueError(
                    "APPROVED status requires an APPROVE decision"
                )

            if self.released_guidance != self.request.proposed_guidance:

                raise ValueError(
                    "Released guidance must match the reviewed proposal"
                )

        elif self.status == "REJECTED":

            if record.decision != "REJECT":

                raise ValueError(
                    "REJECTED status requires a REJECT decision"
                )

            if self.released_guidance is not None:

                raise ValueError(
                    "Rejected approval cannot release guidance"
                )

        return self
