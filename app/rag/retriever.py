from typing import Literal

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app.rag.vector_store import RunbookVectorStore


SearchType = Literal[
    "similarity",
    "mmr",
]


class RunbookRetriever:

    DEFAULT_TOP_K = 5

    MAX_TOP_K = 20

    MAX_FETCH_K = 100

    def __init__(
        self,
        vector_store: RunbookVectorStore,
        search_type: SearchType = "similarity",
        top_k: int = DEFAULT_TOP_K,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ):

        self.vector_store = vector_store

        self.search_type = search_type

        self.top_k = top_k

        self.fetch_k = fetch_k

        self.lambda_mult = lambda_mult

        self._validate_configuration()

        search_kwargs: dict[str, int | float] = {
            "k": self.top_k,
        }

        if self.search_type == "mmr":

            search_kwargs.update(
                {
                    "fetch_k": self.fetch_k,
                    "lambda_mult": self.lambda_mult,
                }
            )

        self.retriever: VectorStoreRetriever = (
            self.vector_store.vector_store.as_retriever(
                search_type=self.search_type,
                search_kwargs=search_kwargs,
            )
        )

    def _validate_configuration(self) -> None:

        if self.search_type not in (
            "similarity",
            "mmr",
        ):

            raise ValueError(
                "Unsupported retrieval search type"
            )

        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or not 1 <= self.top_k <= self.MAX_TOP_K
        ):

            raise ValueError(
                f"top_k must be between 1 and "
                f"{self.MAX_TOP_K}"
            )

        if self.search_type == "mmr":

            if (
                isinstance(self.fetch_k, bool)
                or not isinstance(self.fetch_k, int)
                or not self.top_k
                <= self.fetch_k
                <= self.MAX_FETCH_K
            ):

                raise ValueError(
                    "fetch_k must be greater than or "
                    "equal to top_k and at most 100"
                )

            if (
                isinstance(self.lambda_mult, bool)
                or not isinstance(
                    self.lambda_mult,
                    (int, float),
                )
                or not 0.0 <= self.lambda_mult <= 1.0
            ):

                raise ValueError(
                    "lambda_mult must be between "
                    "0.0 and 1.0"
                )

    async def retrieve(
        self,
        query: str,
    ) -> list[Document]:

        if not isinstance(query, str):

            raise ValueError(
                "Query must be a string"
            )

        query = query.strip()

        if not query:

            raise ValueError(
                "Retrieval query cannot be empty"
            )

        documents = await self.retriever.ainvoke(
            query
        )

        return documents
