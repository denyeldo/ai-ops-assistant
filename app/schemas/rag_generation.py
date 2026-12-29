import re
from functools import lru_cache
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    create_model,
    model_validator,
)

from app.schemas.rag import RAGAnswer


MAX_STATEMENTS = 12
MAX_STATEMENT_CHARS = 600
MAX_CONTEXT_SOURCES = 20

SOURCE_ID_PATTERN = r"^S[1-9][0-9]{0,6}$"


class GroundedStatement(BaseModel):
    """One statement associated with one supporting source."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    source_id: str = Field(
        pattern=SOURCE_ID_PATTERN,
        max_length=8,
    )

    text: str = Field(
        min_length=1,
        max_length=MAX_STATEMENT_CHARS,
        pattern=r"^[^\[\]]+$",
        description=(
            "Statement supported by source_id; "
            "no square brackets or citations."
        ),
    )


class GroundedRAGAnswer(BaseModel):
    """Internal generation contract, not the public REST response."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    status: Literal[
        "ANSWERED",
        "INSUFFICIENT_CONTEXT",
    ]

    statements: list[GroundedStatement] = Field(
        max_length=MAX_STATEMENTS,
    )

    @model_validator(mode="after")
    def validate_statements(self) -> "GroundedRAGAnswer":

        if self.status == "ANSWERED" and not self.statements:

            raise ValueError(
                "Answered responses require statements"
            )

        if self.status == "INSUFFICIENT_CONTEXT" and self.statements:

            raise ValueError(
                "Insufficient-context responses cannot contain statements"
            )

        return self

    def to_rag_answer(self) -> RAGAnswer:
        """Render inline citations from the single source_id representation."""

        if self.status == "INSUFFICIENT_CONTEXT":

            return RAGAnswer(
                status="INSUFFICIENT_CONTEXT",
                answer="Insufficient runbook context.",
                citation_ids=[],
            )

        lines = [
            f"{statement.text} [{statement.source_id}]"
            for statement in self.statements
        ]

        citation_ids = list(
            dict.fromkeys(
                statement.source_id
                for statement in self.statements
            )
        )

        return RAGAnswer(
            status="ANSWERED",
            answer="\n\n".join(lines),
            citation_ids=citation_ids,
        )


@lru_cache(maxsize=32)
def build_grounded_answer_schema(
    source_ids: tuple[str, ...],
) -> type[GroundedRAGAnswer]:
    """Create an output schema limited to the current context's source IDs."""

    if not 1 <= len(source_ids) <= MAX_CONTEXT_SOURCES:

        raise ValueError(
            "Expected between 1 and 20 context source IDs"
        )

    if len(source_ids) != len(set(source_ids)):

        raise ValueError(
            "Duplicate context source IDs are not allowed"
        )

    if any(
        not isinstance(source_id, str)
        or re.fullmatch(
            SOURCE_ID_PATTERN,
            source_id,
        ) is None
        for source_id in source_ids
    ):

        raise ValueError(
            "Invalid context source ID"
        )

    # Pydantic emits an enum of these allowed IDs in the JSON schema.

    allowed_source_id = Literal[source_ids]

    statement_schema = create_model(
        "ContextGroundedStatement",
        __base__=GroundedStatement,
        source_id=(
            allowed_source_id,
            Field(
                description=(
                    "One source ID from the supplied context."
                )
            ),
        ),
    )

    return create_model(
        "ContextGroundedRAGAnswer",
        __base__=GroundedRAGAnswer,
        statements=(
            list[statement_schema],
            Field(
                max_length=MAX_STATEMENTS
            ),
        ),
    )
