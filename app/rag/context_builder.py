import json

from dataclasses import dataclass

from app.rag.scored_retriever import (
    ScoredDocument,
    RetrievalResult,
)


@dataclass(frozen=True)
class ContextSource:

    source_id: str

    chunk_id: str

    document_id: str

    source: str

    chunk_index: int

    similarity: float

    excerpt: str


@dataclass(frozen=True)
class RAGContext:

    context: str

    sources: tuple[ContextSource, ...]

    omitted_count: int

    @property
    def has_context(self) -> bool:

        return bool(self.sources)

    @property
    def source_count(self) -> int:

        return len(self.sources)

    @property
    def character_count(self) -> int:

        return len(self.context)


class RAGContextBuilder:

    DEFAULT_MAX_CONTEXT_CHARS = 6000

    DEFAULT_MAX_SOURCES = 5

    def __init__(
        self,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_sources: int = DEFAULT_MAX_SOURCES,
    ):

        if (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
            or max_context_chars < 2
        ):

            raise ValueError(
                "max_context_chars must be at least 2"
            )

        if (
            isinstance(max_sources, bool)
            or not isinstance(max_sources, int)
            or not 1 <= max_sources <= 20
        ):

            raise ValueError(
                "max_sources must be between 1 and 20"
            )

        self.max_context_chars = max_context_chars

        self.max_sources = max_sources

    @staticmethod
    def _create_source(
        match: ScoredDocument,
        source_number: int,
    ) -> ContextSource | None:

        document = match.document

        metadata = document.metadata

        chunk_id = document.id

        document_id = metadata.get(
            "document_id"
        )

        source = metadata.get(
            "source"
        )

        chunk_index = metadata.get(
            "chunk_index"
        )

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
            or metadata.get("chunk_id") != chunk_id
        ):

            return None

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):

            return None

        if (
            not isinstance(source, str)
            or not source.strip()
        ):

            return None

        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):

            return None

        if not document.page_content.strip():

            return None

        return ContextSource(
            source_id=f"S{source_number}",
            chunk_id=chunk_id,
            document_id=document_id,
            source=source,
            chunk_index=chunk_index,
            similarity=match.similarity,
            excerpt=document.page_content,
        )

    @staticmethod
    def _format_source(
        source: ContextSource,
    ) -> dict:

        return {
            "source_id": source.source_id,
            "chunk_id": source.chunk_id,
            "document_id": source.document_id,
            "source": source.source,
            "chunk_index": source.chunk_index,
            "excerpt": source.excerpt,
        }

    @staticmethod
    def _serialize_context(
        entries: list[dict],
    ) -> str:

        return json.dumps(
            entries,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def build(
        self,
        retrieval_result: RetrievalResult,
    ) -> RAGContext:

        sources: list[ContextSource] = []

        context_entries: list[dict] = []

        seen_chunk_ids: set[str] = set()

        for match in retrieval_result.matches:

            if len(sources) >= self.max_sources:

                break

            source = self._create_source(
                match=match,
                source_number=len(sources) + 1,
            )

            if source is None:

                continue

            if source.chunk_id in seen_chunk_ids:

                continue

            entry = self._format_source(
                source
            )

            candidate_entries = [
                *context_entries,
                entry,
            ]

            candidate_context = (
                self._serialize_context(
                    candidate_entries
                )
            )

            if (
                len(candidate_context)
                > self.max_context_chars
            ):

                continue

            context_entries.append(
                entry
            )

            sources.append(
                source
            )

            seen_chunk_ids.add(
                source.chunk_id
            )

        context = self._serialize_context(
            context_entries
        )

        return RAGContext(
            context=context,
            sources=tuple(sources),
            omitted_count=(
                retrieval_result.matched_count
                - len(sources)
            ),
        )
