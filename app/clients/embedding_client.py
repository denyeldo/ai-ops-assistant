import math

from langchain_core.embeddings import Embeddings

from langchain_ollama import OllamaEmbeddings

from app.config.settings import Settings


class EmbeddingResponseError(RuntimeError):
    pass


class EmbeddingClient(Embeddings):

    DOCUMENT_PREFIX = "search_document: "

    QUERY_PREFIX = "search_query: "

    def __init__(
        self,
        settings: Settings,
        model: str = "nomic-embed-text",
        expected_dimensions: int = 768,
        batch_size: int = 16,
    ):

        if expected_dimensions <= 0:

            raise ValueError(
                "Expected dimensions must be positive"
            )

        if batch_size <= 0:

            raise ValueError(
                "Batch size must be positive"
            )

        self.settings = settings

        self.model = model

        self.expected_dimensions = expected_dimensions

        self.batch_size = batch_size

        self.use_task_prefixes = (
            model.split(":")[0] == "nomic-embed-text"
        )

        self.embedding_model = OllamaEmbeddings(
            model=model,
            base_url=str(
                settings.llm_base_url
            ).rstrip("/"),
            client_kwargs={
                "timeout": settings.llm_timeout,
            },
        )

    def _prepare_text(
        self,
        text: str,
        prefix: str,
    ) -> str:

        if (
            not isinstance(text, str)
            or not text.strip()
        ):

            raise ValueError(
                "Embedding input cannot be empty"
            )

        if self.use_task_prefixes:

            return prefix + text

        return text

    def _validate_vector(
        self,
        vector: list[float],
    ) -> list[float]:

        if not isinstance(vector, list):

            raise EmbeddingResponseError(
                "Embedding must be a list"
            )

        if len(vector) != self.expected_dimensions:

            raise EmbeddingResponseError(
                f"Expected {self.expected_dimensions} "
                f"dimensions but received {len(vector)}"
            )

        for value in vector:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):

                raise EmbeddingResponseError(
                    "Embedding contains invalid numeric values"
                )

        if not any(
            value != 0
            for value in vector
        ):

            raise EmbeddingResponseError(
                "Embedding contains only zero values"
            )

        return [
            float(value)
            for value in vector
        ]

    def _validate_batch(
        self,
        vectors: list[list[float]],
        expected_count: int,
    ) -> list[list[float]]:

        if (
            not isinstance(vectors, list)
            or len(vectors) != expected_count
        ):

            raise EmbeddingResponseError(
                "Embedding response count does not match "
                "the input count"
            )

        return [
            self._validate_vector(vector)
            for vector in vectors
        ]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        prepared_texts = [
            self._prepare_text(
                text,
                self.DOCUMENT_PREFIX,
            )
            for text in texts
        ]

        result: list[list[float]] = []

        for start in range(
            0,
            len(prepared_texts),
            self.batch_size,
        ):

            batch = prepared_texts[
                start:start + self.batch_size
            ]

            vectors = (
                self.embedding_model.embed_documents(
                    batch
                )
            )

            result.extend(
                self._validate_batch(
                    vectors,
                    expected_count=len(batch),
                )
            )

        return result

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        prepared_text = self._prepare_text(
            text,
            self.QUERY_PREFIX,
        )

        vector = self.embedding_model.embed_query(
            prepared_text
        )

        return self._validate_vector(
            vector
        )

    async def aembed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        prepared_texts = [
            self._prepare_text(
                text,
                self.DOCUMENT_PREFIX,
            )
            for text in texts
        ]

        result: list[list[float]] = []

        for start in range(
            0,
            len(prepared_texts),
            self.batch_size,
        ):

            batch = prepared_texts[
                start:start + self.batch_size
            ]

            vectors = await (
                self.embedding_model.aembed_documents(
                    batch
                )
            )

            result.extend(
                self._validate_batch(
                    vectors,
                    expected_count=len(batch),
                )
            )

        return result

    async def aembed_query(
        self,
        text: str,
    ) -> list[float]:

        prepared_text = self._prepare_text(
            text,
            self.QUERY_PREFIX,
        )

        vector = await (
            self.embedding_model.aembed_query(
                prepared_text
            )
        )

        return self._validate_vector(
            vector
        )
