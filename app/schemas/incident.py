from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from app.schemas.chat import (
    IncidentEnvironment,
    TokenUsage,
)


IncidentCategory = Literal[
    "DOWNSTREAM_TIMEOUT",
    "SERVICE_UNAVAILABLE",
    "DATABASE_ERROR",
    "MESSAGE_BACKLOG",
    "RESOURCE_EXHAUSTION",
    "AUTHENTICATION_FAILURE",
    "CONFIGURATION_ERROR",
    "UNKNOWN",
]


AnalysisItem = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=300,
    ),
]


class IncidentAnalysis(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    incident_summary: str = Field(
        min_length=1,
        max_length=600,
        description=(
            "Concise summary based only on "
            "the information supplied by the user"
        ),
    )

    category: IncidentCategory = Field(
        description=(
            "Tentative incident classification, "
            "not a verified root cause"
        ),
    )

    possible_causes: list[AnalysisItem] = Field(
        max_length=5,
        description=(
            "Possible causes, not verified findings. "
            "Return an empty list if insufficient "
            "information is available"
        ),
    )

    recommended_checks: list[AnalysisItem] = Field(
        max_length=5,
        description=(
            "Safe read-only investigation steps"
        ),
    )

    missing_information: list[AnalysisItem] = Field(
        max_length=5,
        description=(
            "Additional information needed "
            "to investigate the incident"
        ),
    )


class IncidentAnalysisResponse(BaseModel):

    request_id: str

    service_name: str | None = None

    environment: IncidentEnvironment | None = None

    analysis: IncidentAnalysis

    severity: Literal["UNKNOWN"] = "UNKNOWN"

    provider: str

    model: str

    latency_ms: float = Field(ge=0)

    usage: TokenUsage | None = None

    answer_mode: Literal[
        "ADVISORY_ONLY"
    ] = "ADVISORY_ONLY"

    verified_live_data: Literal[False] = False

    actions_executed: Literal[False] = False
