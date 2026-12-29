import math

from dataclasses import dataclass
from typing import Literal

from langchain_core.documents import Document

from app.rag.vector_store import RunbookVectorStore

from app.schemas.runbook_filter import RunbookMetadataFilter


RetrievalStatus = Literal[
    "MATCHES_FOUND",
    "INSUFFICIENT_CONTEXT",
]


@dataclass(frozen=True)
class ScoredDocument:

    document: Document

    distance: float

    similarity: float


@dataclass(frozen=True)
class RetrievalResult:

    query: str

    top_k: int

    min_similarity: float

    candidate_count: int

    matches: tuple[ScoredDocument, ...]

    @property
    def matched_count(self) -> int:

        return len(self.matches)

    @property
    def rejected_count(self) -> int:

        return (
            self.candidate_count
            - self.matched_count
        )

    @property
    def has_context(self) -> bool:

        return bool(self.matches)

    @property
    def status(self) -> RetrievalStatus:

        if self.has_context:

            return "MATCHES_FOUND"

        return "INSUFFICIENT_CONTEXT"

    @property
    def documents(self) -> list[Document]:

        return [
            match.document
            for match in self.matches
        ]


class ScoredRunbookRetriever:

    DEFAULT_TOP_K = 5

    DEFAULT_MIN_SIMILARITY = 0.5

    DISTANCE_TOLERANCE = 0.000001

    def __init__(
        self,
        vector_store: RunbookVectorStore,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ):

        self.vector_store = vector_store

        self.top_k = top_k

        self.min_similarity = min_similarity

        self._validate_configuration()

    def _validate_configuration(self) -> None:

        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or not 1 <= self.top_k
            <= RunbookVectorStore.MAX_TOP_K
        ):

            raise ValueError(
                "Invalid retrieval top_k"
            )

        if (
            isinstance(self.min_similarity, bool)
            or not isinstance(
                self.min_similarity,
                (int, float),
            )
            or not math.isfinite(
                self.min_similarity
            )
            or not 0.0 <= self.min_similarity <= 1.0
        ):

            raise ValueError(
                "min_similarity must be between "
                "0.0 and 1.0"
            )

    @classmethod
    def _distance_to_similarity(
        cls,
        distance: float,
    ) -> float:

        if not math.isfinite(distance):

            raise ValueError(
                "Non-finite cosine distance"
            )

        if not (
            -cls.DISTANCE_TOLERANCE
            <= distance
            <= 2.0 + cls.DISTANCE_TOLERANCE
        ):

            raise ValueError(
                f"Invalid cosine distance: {distance}"
            )

        distance = max(
            0.0,
            min(2.0, distance),
        )

        return 1.0 - distance

    async def retrieve(self, query: str, *, metadata_filter: RunbookMetadataFilter | None=None) -> RetrievalResult:
        _metadata_filter_kwargs = {}
        if metadata_filter is not None:
            if not isinstance(metadata_filter, RunbookMetadataFilter):
                raise TypeError('metadata_filter must be a RunbookMetadataFilter')
            if metadata_filter.has_filters:
                _metadata_filter_kwargs['metadata_filter'] = metadata_filter
        if not isinstance(query, str):
            raise ValueError('Query must be a string')
        query = query.strip()
        if not query:
            raise ValueError('Retrieval query cannot be empty')
        candidates = await self.vector_store.similarity_search_with_score(query=query, top_k=self.top_k, **_metadata_filter_kwargs)
        matches: list[ScoredDocument] = []
        for document, distance in candidates:
            similarity = self._distance_to_similarity(distance)
            if similarity < self.min_similarity:
                continue
            matches.append(ScoredDocument(document=document, distance=distance, similarity=similarity))
        return RetrievalResult(query=query, top_k=self.top_k, min_similarity=self.min_similarity, candidate_count=len(candidates), matches=tuple(matches))
