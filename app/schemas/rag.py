from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.schemas.chat import TokenUsage

from app.schemas.runbook_filter import RunbookMetadataFilter


RAGStatus = Literal[
    "ANSWERED",
    "INSUFFICIENT_CONTEXT",
]


CitationId = Annotated[
    str,
    Field(
        pattern=r"^S[1-9][0-9]*$",
        max_length=8,
    ),
]


class RAGRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        strict=True,
    )

    min_similarity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    metadata_filter: RunbookMetadataFilter | None = None


class RAGAnswer(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    status: RAGStatus

    answer: str = Field(
        min_length=1,
        max_length=8000,
    )

    citation_ids: list[CitationId] = Field(
        max_length=20,
    )

    @model_validator(mode="after")
    def validate_citations(self) -> "RAGAnswer":

        if (
            self.status == "ANSWERED"
            and not self.citation_ids
        ):

            raise ValueError(
                "An answered response requires citations"
            )

        if (
            self.status == "INSUFFICIENT_CONTEXT"
            and self.citation_ids
        ):

            raise ValueError(
                "An insufficient-context response "
                "cannot contain citations"
            )

        if (
            len(self.citation_ids)
            != len(set(self.citation_ids))
        ):

            raise ValueError(
                "Duplicate citation IDs are not allowed"
            )

        return self


class RAGCitation(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    source_id: CitationId

    chunk_id: str = Field(
        min_length=1,
    )

    document_id: str = Field(
        min_length=1,
    )

    source: str = Field(
        min_length=1,
    )

    chunk_index: int = Field(
        ge=0,
    )

    similarity: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    excerpt: str = Field(
        min_length=1,
    )


class RAGRetrievalMetadata(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    top_k: int = Field(
        ge=1,
        le=20,
    )

    min_similarity: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    candidate_count: int = Field(
        ge=0,
    )

    matched_count: int = Field(
        ge=0,
    )

    rejected_count: int = Field(
        ge=0,
    )

    context_source_count: int = Field(
        ge=0,
    )

    omitted_count: int = Field(
        ge=0,
    )

    context_characters: int = Field(
        ge=0,
    )

    @model_validator(mode="after")
    def validate_counts(
        self,
    ) -> "RAGRetrievalMetadata":

        if self.candidate_count > self.top_k:

            raise ValueError(
                "Candidate count cannot exceed top_k"
            )

        if (
            self.candidate_count
            != self.matched_count + self.rejected_count
        ):

            raise ValueError(
                "Invalid retrieval candidate counts"
            )

        if (
            self.matched_count
            != self.context_source_count
            + self.omitted_count
        ):

            raise ValueError(
                "Invalid context source counts"
            )

        return self


class RAGResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    request_id: str = Field(
        min_length=1,
    )

    question: str = Field(
        min_length=1,
    )

    status: RAGStatus

    answer: str = Field(
        min_length=1,
    )

    sources: list[RAGCitation] = Field(
        max_length=20,
    )

    retrieval: RAGRetrievalMetadata

    provider: str

    model: str

    latency_ms: float = Field(
        ge=0.0,
        allow_inf_nan=False,
    )

    usage: TokenUsage | None = None

    llm_used: bool

    verified_live_data: Literal[False] = False

    actions_executed: Literal[False] = False

    @model_validator(mode="after")
    def validate_response(self) -> "RAGResponse":

        if self.status == "ANSWERED":

            if not self.sources:

                raise ValueError(
                    "Answered responses require sources"
                )

            # Deterministic, cited answers are also supported.

        if (
            self.status == "INSUFFICIENT_CONTEXT"
            and self.sources
        ):

            raise ValueError(
                "Insufficient-context responses "
                "cannot contain cited sources"
            )

        if not self.llm_used and self.usage is not None:

            raise ValueError(
                "Token usage requires LLM execution"
            )

        if (
            len(self.sources)
            > self.retrieval.context_source_count
        ):

            raise ValueError(
                "Cited sources cannot exceed context sources"
            )

        source_ids = [
            source.source_id
            for source in self.sources
        ]

        if len(source_ids) != len(set(source_ids)):

            raise ValueError(
                "Duplicate source IDs are not allowed"
            )

        return self
