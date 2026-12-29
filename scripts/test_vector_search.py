import argparse
import asyncio
import time

from app.config.settings import get_settings

from app.clients.embedding_client import EmbeddingClient
from app.rag.vector_store import RunbookVectorStore


DEFAULT_QUERIES = [
    "How to investigate an FX booking timeout?",
    "Can I retry a payment after an FX timeout?",
    "How to investigate downstream service failures?",
    "What information is required for incident escalation?",
    "How to reset my email password?",
]


async def execute_search(
    store: RunbookVectorStore,
    query: str,
    top_k: int,
) -> None:

    print("\n" + "=" * 70)

    print("Query:", query)
    print("Top K:", top_k)

    print("=" * 70)

    start_time = time.perf_counter()

    results = await store.similarity_search_with_score(
        query=query,
        top_k=top_k,
    )

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    print("Results returned:", len(results))

    print(
        f"Retrieval latency: {elapsed_ms:.2f} ms"
    )

    if not results:

        print("No documents found")

        return

    for rank, (document, distance) in enumerate(
        results,
        start=1,
    ):

        similarity = 1.0 - distance

        metadata = document.metadata

        print("\n" + "-" * 70)

        print("Rank:", rank)

        print("Chunk ID:", document.id)

        print(
            "Document ID:",
            metadata.get("document_id"),
        )

        print(
            "Source:",
            metadata.get("source"),
        )

        print(
            "Chunk index:",
            metadata.get("chunk_index"),
        )

        print(
            f"Cosine distance: {distance:.6f}"
        )

        print(
            f"Cosine similarity: {similarity:.6f}"
        )

        print("\nContent:")

        print(document.page_content)


async def main(
    queries: list[str],
    top_k: int,
) -> None:

    settings = get_settings()

    embedding_client = EmbeddingClient(
        settings=settings,
    )

    store = await RunbookVectorStore.create(
        embedding_client=embedding_client,
    )

    try:

        document_count = await store.document_count()

        print("AIOps Assistant - Vector Search")

        print("Database:", store.settings.database)

        print("Table:", store.settings.table)

        print("Stored chunks:", document_count)

        if document_count == 0:

            print(
                "Vector store is empty. "
                "Run document ingestion first."
            )

            return

        for query in queries:

            await execute_search(
                store=store,
                query=query,
                top_k=top_k,
            )

    finally:

        await store.close()

        print("\nDatabase connections closed")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Test PostgreSQL vector retrieval"
    )

    parser.add_argument(
        "--query",
        action="append",
        help="Query to execute",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        choices=range(1, 21),
        metavar="1-20",
        help="Number of documents to retrieve",
    )

    args = parser.parse_args()

    queries = args.query or DEFAULT_QUERIES

    asyncio.run(
        main(
            queries=queries,
            top_k=args.top_k,
        )
    )
