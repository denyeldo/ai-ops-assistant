import argparse
import asyncio
import time

from langchain_core.documents import Document

from app.config.settings import get_settings
from app.clients.embedding_client import EmbeddingClient

from app.rag.vector_store import RunbookVectorStore
from app.rag.retriever import RunbookRetriever
from app.rag.scored_retriever import ScoredRunbookRetriever


DEFAULT_QUERIES = [
    "How to investigate FX booking timeout?",
    "Can I retry immediately after an FX timeout?",
    "What information is required for incident escalation?",
    "How do I reset my email password?",
]


def print_documents(
    title: str,
    documents: list[Document],
    elapsed_ms: float,
) -> None:

    print("\n" + "-" * 70)

    print(title)

    print("-" * 70)

    print("Documents returned:", len(documents))

    print(
        f"Retrieval latency: {elapsed_ms:.2f} ms"
    )

    for rank, document in enumerate(
        documents,
        start=1,
    ):

        print("\nRank:", rank)

        print("Chunk ID:", document.id)

        print(
            "Source:",
            document.metadata.get("source"),
        )

        preview = (
            document.page_content
            .replace("\n", " ")
        )

        print(
            "Content preview:",
            preview[:200],
        )


async def compare_retrievers(
    query: str,
    similarity_retriever: RunbookRetriever,
    mmr_retriever: RunbookRetriever,
    scored_retriever: ScoredRunbookRetriever,
) -> None:

    print("\n" + "=" * 70)

    print("QUERY:", query)

    print("=" * 70)

    # Strategy 1: Similarity retrieval

    start_time = time.perf_counter()

    similarity_documents = (
        await similarity_retriever.retrieve(
            query=query,
        )
    )

    similarity_latency = (
        time.perf_counter() - start_time
    ) * 1000

    print_documents(
        title="STRATEGY 1: SIMILARITY",
        documents=similarity_documents,
        elapsed_ms=similarity_latency,
    )

    # Strategy 2: MMR retrieval

    start_time = time.perf_counter()

    mmr_documents = (
        await mmr_retriever.retrieve(
            query=query,
        )
    )

    mmr_latency = (
        time.perf_counter() - start_time
    ) * 1000

    print_documents(
        title="STRATEGY 2: MMR",
        documents=mmr_documents,
        elapsed_ms=mmr_latency,
    )

    # Strategy 3: Score-based retrieval

    start_time = time.perf_counter()

    scored_result = (
        await scored_retriever.retrieve(
            query=query,
        )
    )

    scored_latency = (
        time.perf_counter() - start_time
    ) * 1000

    print("\n" + "-" * 70)

    print("STRATEGY 3: SCORE THRESHOLD")

    print("-" * 70)

    print("Status:", scored_result.status)

    print(
        "Minimum similarity:",
        scored_result.min_similarity,
    )

    print(
        "Candidates:",
        scored_result.candidate_count,
    )

    print(
        "Accepted:",
        scored_result.matched_count,
    )

    print(
        "Rejected:",
        scored_result.rejected_count,
    )

    print(
        f"Retrieval latency: {scored_latency:.2f} ms"
    )

    for rank, match in enumerate(
        scored_result.matches,
        start=1,
    ):

        print("\nRank:", rank)

        print(
            "Chunk ID:",
            match.document.id,
        )

        print(
            f"Distance: {match.distance:.6f}"
        )

        print(
            f"Similarity: {match.similarity:.6f}"
        )

        preview = (
            match.document.page_content
            .replace("\n", " ")
        )

        print(
            "Content preview:",
            preview[:200],
        )

    # Compare retrieved document IDs

    similarity_ids = {
        document.id
        for document in similarity_documents
    }

    mmr_ids = {
        document.id
        for document in mmr_documents
    }

    scored_ids = {
        match.document.id
        for match in scored_result.matches
    }

    common_ids = (
        similarity_ids & mmr_ids
    )

    mmr_only_ids = (
        mmr_ids - similarity_ids
    )

    similarity_only_ids = (
        similarity_ids - mmr_ids
    )

    threshold_removed_ids = (
        similarity_ids - scored_ids
    )

    # Print comparison summary

    print("\n" + "=" * 70)

    print("COMPARISON SUMMARY")

    print("=" * 70)

    print(
        f"{'Strategy':<20}"
        f"{'Documents':>12}"
        f"{'Latency (ms)':>18}"
    )

    print("-" * 50)

    print(
        f"{'Similarity':<20}"
        f"{len(similarity_documents):>12}"
        f"{similarity_latency:>18.2f}"
    )

    print(
        f"{'MMR':<20}"
        f"{len(mmr_documents):>12}"
        f"{mmr_latency:>18.2f}"
    )

    print(
        f"{'Score threshold':<20}"
        f"{scored_result.matched_count:>12}"
        f"{scored_latency:>18.2f}"
    )

    print("\nCommon similarity/MMR IDs:")

    print(sorted(common_ids))

    print("\nIDs unique to MMR:")

    print(sorted(mmr_only_ids))

    print("\nIDs unique to similarity:")

    print(sorted(similarity_only_ids))

    print("\nSimilarity IDs absent after thresholding:")

    print(sorted(threshold_removed_ids))

    print(
        "\nSuitable context found:",
        scored_result.has_context,
    )


async def main(
    args: argparse.Namespace,
) -> None:

    settings = get_settings()

    embedding_client = EmbeddingClient(
        settings=settings,
    )

    store = await RunbookVectorStore.create(
        embedding_client=embedding_client,
    )

    try:

        print("AIOps Assistant - Retriever Comparison")

        print("Database:", store.settings.database)

        print(
            "Stored chunks:",
            await store.document_count(),
        )

        print("Top K:", args.top_k)

        print("MMR Fetch K:", args.fetch_k)

        print("MMR Lambda:", args.lambda_mult)

        print(
            "Minimum similarity:",
            args.min_similarity,
        )

        similarity_retriever = RunbookRetriever(
            vector_store=store,
            search_type="similarity",
            top_k=args.top_k,
        )

        mmr_retriever = RunbookRetriever(
            vector_store=store,
            search_type="mmr",
            top_k=args.top_k,
            fetch_k=args.fetch_k,
            lambda_mult=args.lambda_mult,
        )

        scored_retriever = ScoredRunbookRetriever(
            vector_store=store,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
        )

        queries = args.query or DEFAULT_QUERIES

        for query in queries:

            await compare_retrievers(
                query=query,
                similarity_retriever=similarity_retriever,
                mmr_retriever=mmr_retriever,
                scored_retriever=scored_retriever,
            )

    finally:

        await store.close()

        print("\nDatabase connections closed")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Compare LangChain retrieval strategies"
    )

    parser.add_argument(
        "--query",
        action="append",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        choices=range(1, 21),
        metavar="1-20",
    )

    parser.add_argument(
        "--fetch-k",
        type=int,
        default=20,
        choices=range(1, 101),
        metavar="1-100",
    )

    parser.add_argument(
        "--lambda-mult",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    if args.fetch_k < args.top_k:

        parser.error(
            "--fetch-k must be greater than or "
            "equal to --top-k"
        )

    if not 0.0 <= args.lambda_mult <= 1.0:

        parser.error(
            "--lambda-mult must be between 0 and 1"
        )

    if not 0.0 <= args.min_similarity <= 1.0:

        parser.error(
            "--min-similarity must be between 0 and 1"
        )

    asyncio.run(
        main(args)
    )
