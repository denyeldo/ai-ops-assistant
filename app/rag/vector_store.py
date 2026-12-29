from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from langchain_postgres import PGEngine, PGVectorStore

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    create_async_engine,
)

from app.config.vector_settings import (
    VectorSettings,
    get_vector_settings,
)

from app.rag.metadata_vector_search import MetadataVectorSearch

from app.schemas.runbook_filter import RunbookMetadataFilter


class RunbookVectorStore:

    DEFAULT_TOP_K = 5
    MAX_TOP_K = 20

    def __init__(
        self,
        settings: VectorSettings,
        sqlalchemy_engine: AsyncEngine,
        pg_engine: PGEngine,
        vector_store: PGVectorStore,
    ):

        self.settings = settings
        self.sqlalchemy_engine = sqlalchemy_engine
        self.pg_engine = pg_engine
        self.vector_store = vector_store

        self._metadata_search: MetadataVectorSearch | None = None

    @classmethod
    async def create(
        cls,
        embedding_client: Embeddings,
        settings: VectorSettings | None = None,
    ) -> "RunbookVectorStore":

        settings = (
            settings or get_vector_settings()
        )

        sqlalchemy_engine = create_async_engine(
            url=settings.database_url,
            pool_size=settings.pool_size,
            max_overflow=settings.max_overflow,
            pool_pre_ping=True,
            pool_timeout=30,
            echo=False,
            hide_parameters=True,
        )

        try:

            pg_engine = PGEngine.from_engine(
                engine=sqlalchemy_engine,
            )

            vector_store = await PGVectorStore.create(
                engine=pg_engine,
                embedding_service=embedding_client,
                table_name=settings.table,
                schema_name=settings.schema_name,
                id_column="langchain_id",
                content_column="content",
                embedding_column="embedding",
                metadata_json_column="langchain_metadata",
                k=cls.DEFAULT_TOP_K,
            )

            return cls(
                settings=settings,
                sqlalchemy_engine=sqlalchemy_engine,
                pg_engine=pg_engine,
                vector_store=vector_store,
            )

        except BaseException:

            await sqlalchemy_engine.dispose()

            raise

    def _get_metadata_search(self) -> MetadataVectorSearch:

        if self._metadata_search is None:

            self._metadata_search = MetadataVectorSearch(
                engine=self.sqlalchemy_engine,
                embedding_client=self.vector_store.embeddings,
                settings=self.settings,
            )

        return self._metadata_search

    async def add_documents(
        self,
        documents: list[Document],
    ) -> list[str]:

        if not documents:
            return []

        document_ids: list[str] = []

        for document in documents:

            if not document.id:
                raise ValueError(
                    "Document ID is required"
                )

            if not document.id.strip():
                raise ValueError(
                    "Document ID cannot be empty"
                )

            if not document.page_content.strip():
                raise ValueError(
                    "Document content cannot be empty"
                )

            if (
                document.metadata.get("chunk_id")
                != document.id
            ):

                raise ValueError(
                    "Document ID and chunk ID must match"
                )

            document_ids.append(
                document.id
            )

        if len(document_ids) != len(set(document_ids)):

            raise ValueError(
                "Duplicate document IDs in batch"
            )

        return await self.vector_store.aadd_documents(
            documents=documents,
            ids=document_ids,
        )

    async def similarity_search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        metadata_filter: RunbookMetadataFilter | None = None,
    ) -> list[Document]:

        query = self._validate_search(
            query=query,
            top_k=top_k,
        )

        if self._has_metadata_filter(metadata_filter):

            results = await self.similarity_search_with_score(
                query=query,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )

            return [
                document
                for document, _ in results
            ]

        return await self.vector_store.asimilarity_search(
            query=query,
            k=top_k,
        )

    async def similarity_search_with_score(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        metadata_filter: RunbookMetadataFilter | None = None,
    ) -> list[tuple[Document, float]]:

        query = self._validate_search(
            query=query,
            top_k=top_k,
        )

        if self._has_metadata_filter(metadata_filter):

            return await self._get_metadata_search().similarity_search_with_score(
                query=query,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )

        results = (
            await self.vector_store
            .asimilarity_search_with_score(
                query=query,
                k=top_k,
            )
        )

        return [
            (document, float(distance))
            for document, distance in results
        ]

    @staticmethod
    def _has_metadata_filter(
        metadata_filter: RunbookMetadataFilter | None,
    ) -> bool:

        if metadata_filter is None:
            return False

        if not isinstance(
            metadata_filter,
            RunbookMetadataFilter,
        ):

            raise TypeError(
                "metadata_filter must be a RunbookMetadataFilter"
            )

        return metadata_filter.has_filters

    async def get_documents(
        self,
        document_ids: list[str],
    ) -> list[Document]:

        if not document_ids:
            return []

        self._validate_ids(document_ids)

        return await self.vector_store.aget_by_ids(
            ids=document_ids,
        )

    async def delete_documents(
        self,
        document_ids: list[str],
    ) -> bool | None:

        if not document_ids:
            raise ValueError(
                "At least one document ID is required"
            )

        self._validate_ids(document_ids)

        return await self.vector_store.adelete(
            ids=document_ids,
        )

    async def document_count(self) -> int:

        schema = self.settings.schema_name
        table = self.settings.table

        statement = text(
            f'SELECT COUNT(*) FROM "{schema}"."{table}"'
        )

        async with self.sqlalchemy_engine.connect() as conn:

            result = await conn.execute(
                statement
            )

            return int(result.scalar_one())

    @classmethod
    def _validate_search(
        cls,
        query: str,
        top_k: int,
    ) -> str:

        query = query.strip()

        if not query:
            raise ValueError(
                "Search query cannot be empty"
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= cls.MAX_TOP_K
        ):

            raise ValueError(
                f"top_k must be between 1 and "
                f"{cls.MAX_TOP_K}"
            )

        return query

    @staticmethod
    def _validate_ids(
        document_ids: list[str],
    ) -> None:

        for document_id in document_ids:

            if (
                not isinstance(document_id, str)
                or not document_id.strip()
            ):

                raise ValueError(
                    "Document IDs must be non-empty strings"
                )

    async def close(self) -> None:

        await self.pg_engine.close()
