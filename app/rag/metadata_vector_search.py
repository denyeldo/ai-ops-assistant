import json
from math import isfinite

from langchain_core.documents import Document
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.clients.embedding_client import EmbeddingClient
from app.config.vector_settings import VectorSettings
from app.schemas.runbook_filter import RunbookMetadataFilter


class MetadataVectorSearch:
    """Read-only PostgreSQL vector search with exact JSONB metadata filters."""

    MAX_TOP_K = 20

    def __init__(
        self,
        engine: AsyncEngine,
        embedding_client: EmbeddingClient,
        settings: VectorSettings,
    ):
        self.engine = engine
        self.embedding_client = embedding_client

        # Identifiers come from trusted application settings, not requests.

        preparer = engine.dialect.identifier_preparer

        schema = preparer.quote_identifier(
            settings.schema_name
        )

        table = preparer.quote_identifier(
            settings.table
        )

        qualified_table = f"{schema}.{table}"

        # Bind all runtime values. Text casts make the wire types explicit.

        self.statement = text(
            f"""
            SELECT
                langchain_id,
                content,
                langchain_metadata,
                embedding <=> CAST(CAST(:query_vector AS text) AS vector)
                    AS distance
            FROM {qualified_table}
            WHERE embedding IS NOT NULL
              AND langchain_metadata @>
                  CAST(CAST(:metadata_filter AS text) AS jsonb)
            ORDER BY embedding <=>
                CAST(CAST(:query_vector AS text) AS vector)
            LIMIT :top_k
            """
        )

    async def similarity_search_with_score(
        self,
        query: str,
        top_k: int,
        metadata_filter: RunbookMetadataFilter,
    ) -> list[tuple[Document, float]]:

        if not isinstance(query, str) or not query.strip():

            raise ValueError(
                "Query must not be empty"
            )

        if type(top_k) is not int or not 1 <= top_k <= self.MAX_TOP_K:

            raise ValueError(
                "top_k must be between 1 and 20"
            )

        if not isinstance(metadata_filter, RunbookMetadataFilter):

            raise TypeError(
                "RunbookMetadataFilter is required"
            )

        criteria = metadata_filter.to_metadata_filter()

        if not criteria:

            raise ValueError(
                "At least one metadata filter is required"
            )

        embedding = await self.embedding_client.aembed_query(
            query
        )

        parameters = {
            "query_vector": json.dumps(
                embedding,
                allow_nan=False,
            ),

            "metadata_filter": json.dumps(
                criteria
            ),

            "top_k": top_k,
        }

        async with self.engine.connect() as connection:

            result = await connection.execute(
                self.statement,
                parameters,
            )

            rows = result.mappings().all()

        matches: list[tuple[Document, float]] = []

        for row in rows:

            metadata = row["langchain_metadata"]

            if not isinstance(metadata, dict):

                raise ValueError(
                    "Invalid stored runbook metadata"
                )

            # Defensive check: never return a row outside the requested scope.

            if any(
                metadata.get(key) != value
                for key, value in criteria.items()
            ):

                raise ValueError(
                    "Retrieved document does not match metadata filter"
                )

            distance = float(
                row["distance"]
            )

            if not isfinite(distance):

                raise ValueError(
                    "Invalid cosine distance returned by PostgreSQL"
                )

            document = Document(
                id=str(row["langchain_id"]),
                page_content=row["content"],
                metadata=metadata,
            )

            matches.append(
                (document, distance)
            )

        return matches
