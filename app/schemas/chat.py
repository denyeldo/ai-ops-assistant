from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


IncidentEnvironment = Literal[
    "development",
    "test",
    "staging",
    "production",
]


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    message: str = Field(
        min_length=5,
        max_length=4000,
    )

    service_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    environment: IncidentEnvironment | None = None

    log_excerpt: str | None = Field(
        default=None,
        max_length=8000,
    )


class TokenUsage(BaseModel):

    input_tokens: int = Field(
        ge=0,
    )

    output_tokens: int = Field(
        ge=0,
    )

    total_tokens: int = Field(
        ge=0,
    )


class ChatResponse(BaseModel):

    request_id: str

    message: str

    service_name: str | None = None

    environment: IncidentEnvironment | None = None

    provider: str

    model: str

    latency_ms: float = Field(
        ge=0,
    )

    usage: TokenUsage | None = None

    answer_mode: Literal[
        "ADVISORY_ONLY"
    ] = "ADVISORY_ONLY"

    verified_live_data: Literal[False] = False

    actions_executed: Literal[False] = False