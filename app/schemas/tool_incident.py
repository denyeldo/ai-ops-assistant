from typing import (
    Any,
    Literal,
    Self,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

from app.schemas.chat import (
    IncidentEnvironment,
    TokenUsage,
)


class ToolExecutionRecord(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    tool_call_id: str = Field(
        min_length=1
    )

    tool_name: str = Field(
        min_length=1
    )

    status: Literal[
        "SUCCESS",
        "REJECTED",
        "ERROR",
    ]

    latency_ms: float = Field(
        ge=0
    )

    error_code: str | None = None

    lookup_status: Literal[
        "FOUND",
        "NOT_FOUND",
    ] | None = None

    evidence_id: str | None = None

    @model_validator(mode="after")
    def validate_execution(
        self,
    ) -> Self:

        if self.status == "SUCCESS":

            if self.error_code is not None:

                raise ValueError(
                    "Successful execution cannot have an error code"
                )

            if self.lookup_status is None:

                raise ValueError(
                    "Successful execution requires lookup status"
                )

            if (
                self.lookup_status == "FOUND"
                and not self.evidence_id
            ):

                raise ValueError(
                    "Found data requires an evidence ID"
                )

            if (
                self.lookup_status == "NOT_FOUND"
                and self.evidence_id is not None
            ):

                raise ValueError(
                    "Missing data cannot have an evidence ID"
                )

        else:

            if not self.error_code:

                raise ValueError(
                    "Failed execution requires an error code"
                )

            if (
                self.lookup_status is not None
                or self.evidence_id is not None
            ):

                raise ValueError(
                    "Rejected or failed execution "
                    "cannot provide evidence"
                )

        return self


class ToolEvidence(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    evidence_id: str = Field(
        min_length=1
    )

    tool_call_id: str = Field(
        min_length=1
    )

    tool_name: Literal[
        "get_service_health",
        "get_recent_errors",
    ]

    data_source: Literal[
        "SIMULATED"
    ] = "SIMULATED"

    verified_live_data: Literal[
        False
    ] = False

    result: dict[str, Any]

    @model_validator(mode="after")
    def validate_evidence(
        self,
    ) -> Self:

        if self.result.get("lookup_status") != "FOUND":

            raise ValueError(
                "Evidence must originate from a successful lookup"
            )

        if self.result.get("data_source") != "SIMULATED":

            raise ValueError(
                "Unexpected evidence data source"
            )

        if self.result.get("verified_live_data") is not False:

            raise ValueError(
                "Simulated evidence cannot be marked as live data"
            )

        return self


class ToolIncidentResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    request_id: str

    message: str = Field(
        min_length=1
    )

    service_name: str | None = None

    environment: IncidentEnvironment | None = None

    provider: str

    model: str

    latency_ms: float = Field(
        ge=0
    )

    usage: TokenUsage | None = None

    llm_calls: int = Field(
        ge=1
    )

    tool_executions: list[ToolExecutionRecord] = Field(
        default_factory=list
    )

    evidence: list[ToolEvidence] = Field(
        default_factory=list
    )

    verified_live_data: Literal[
        False
    ] = False

    actions_executed: Literal[
        False
    ] = False

    @computed_field
    @property
    def tool_call_count(self) -> int:

        return len(
            self.tool_executions
        )

    @computed_field
    @property
    def successful_tool_count(self) -> int:

        return sum(
            execution.status == "SUCCESS"
            for execution in self.tool_executions
        )

    @computed_field
    @property
    def evidence_count(self) -> int:

        return len(
            self.evidence
        )

    @computed_field
    @property
    def answer_mode(self) -> Literal[
        "ADVISORY_ONLY",
        "SIMULATED_EVIDENCE",
    ]:

        if self.evidence:

            return "SIMULATED_EVIDENCE"

        return "ADVISORY_ONLY"

    @model_validator(mode="after")
    def validate_evidence_links(
        self,
    ) -> Self:

        executions_by_id = {
            execution.tool_call_id: execution
            for execution in self.tool_executions
        }

        if len(executions_by_id) != len(
            self.tool_executions
        ):

            raise ValueError(
                "Duplicate tool call IDs"
            )

        evidence_by_id = {
            evidence.evidence_id: evidence
            for evidence in self.evidence
        }

        if len(evidence_by_id) != len(
            self.evidence
        ):

            raise ValueError(
                "Duplicate evidence IDs"
            )

        for execution in self.tool_executions:

            if execution.evidence_id is None:

                continue

            evidence = evidence_by_id.get(
                execution.evidence_id
            )

            if evidence is None:

                raise ValueError(
                    "Referenced evidence does not exist"
                )

            if (
                evidence.tool_call_id
                != execution.tool_call_id
                or evidence.tool_name
                != execution.tool_name
            ):

                raise ValueError(
                    "Evidence does not match tool execution"
                )

        for evidence in self.evidence:

            execution = executions_by_id.get(
                evidence.tool_call_id
            )

            if (
                execution is None
                or execution.status != "SUCCESS"
                or execution.lookup_status != "FOUND"
                or execution.evidence_id != evidence.evidence_id
                or execution.tool_name != evidence.tool_name
            ):

                raise ValueError(
                    "Evidence has no matching successful execution"
                )

        return self
