import argparse
import asyncio

from langchain_ollama import ChatOllama

from app.config.settings import get_settings
from app.clients.embedding_client import EmbeddingClient

from app.rag.vector_store import RunbookVectorStore
from app.rag.context_builder import RAGContextBuilder

from app.schemas.rag import (
    RAGRequest,
    RAGResponse,
)

from app.chains.rag_chain import (
    RAGChain,
    RAGGenerationError,
)


DEFAULT_QUERIES = [
    "How to investigate an FX booking timeout?",
    "Can I retry immediately after an FX booking timeout?",
    "What information is required for incident escalation?",
    "How do I reset my email password?",
]


async def verify_response(
    response: RAGResponse,
    store: RunbookVectorStore,
) -> None:

    if response.verified_live_data:

        raise RuntimeError(
            "Unexpected live-data verification claim"
        )

    if response.actions_executed:

        raise RuntimeError(
            "Unexpected action execution claim"
        )

    if not response.llm_used:

        if response.usage is not None:

            raise RuntimeError(
                "Token usage exists without LLM execution"
            )

    if response.retrieval.context_source_count == 0:

        if response.llm_used:

            raise RuntimeError(
                "LLM called without available context"
            )

        if response.status != "INSUFFICIENT_CONTEXT":

            raise RuntimeError(
                "Invalid empty-context status"
            )

    if response.status == "INSUFFICIENT_CONTEXT":

        if response.sources:

            raise RuntimeError(
                "Unexpected citations in fallback response"
            )

        print("Fallback validation: PASS")

        return

    if not response.sources:

        raise RuntimeError(
            "Answered response has no citations"
        )

    # Retrieve cited documents directly from PostgreSQL

    chunk_ids = [
        source.chunk_id
        for source in response.sources
    ]

    saved_documents = await store.get_documents(
        document_ids=chunk_ids,
    )

    saved_by_id = {
        document.id: document
        for document in saved_documents
    }

    # Independently verify citation provenance

    for source in response.sources:

        document = saved_by_id.get(
            source.chunk_id
        )

        if document is None:

            raise RuntimeError(
                f"Cited chunk not found: "
                f"{source.chunk_id}"
            )

        if (
            document.page_content
            != source.excerpt
        ):

            raise RuntimeError(
                f"Citation excerpt mismatch: "
                f"{source.source_id}"
            )

        metadata = document.metadata

        if (
            metadata.get("chunk_id")
            != source.chunk_id
        ):

            raise RuntimeError(
                "Citation chunk ID mismatch"
            )

        if (
            metadata.get("document_id")
            != source.document_id
        ):

            raise RuntimeError(
                "Citation document ID mismatch"
            )

        if (
            metadata.get("source")
            != source.source
        ):

            raise RuntimeError(
                "Citation source filename mismatch"
            )

        if (
            metadata.get("chunk_index")
            != source.chunk_index
        ):

            raise RuntimeError(
                "Citation chunk index mismatch"
            )

        if (
            source.similarity
            < response.retrieval.min_similarity
        ):

            raise RuntimeError(
                "Citation similarity below threshold"
            )

        print(
            f"Citation {source.source_id}: "
            f"PASS ({source.chunk_id})"
        )

    print("Citation provenance: PASS")


async def execute_question(
    chain: RAGChain,
    store: RunbookVectorStore,
    question: str,
    args: argparse.Namespace,
) -> RAGResponse:

    print("\n" + "=" * 70)

    print("QUESTION:", question)

    print("=" * 70)

    request = RAGRequest(
        question=question,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )

    response = await chain.ask(
        request
    )

    print(
        response.model_dump_json(
            indent=4
        )
    )

    print("\n--- Response verification ---")

    await verify_response(
        response=response,
        store=store,
    )

    if args.expect_status is not None:

        if response.status != args.expect_status:

            raise RuntimeError(
                f"Expected status {args.expect_status}, "
                f"received {response.status}"
            )

    if args.expect_no_llm and response.llm_used:

        raise RuntimeError(
            "Expected LLM execution to be skipped"
        )

    print("\nResponse validation: PASS")

    return response


async def main(
    args: argparse.Namespace,
) -> int:

    settings = get_settings()

    embedding_client = EmbeddingClient(
        settings=settings,
    )

    chat_model = ChatOllama(
        model=settings.llm_model,
        base_url=str(
            settings.llm_base_url
        ).rstrip("/"),
        temperature=settings.llm_temperature,
        num_predict=settings.llm_num_predict,
        client_kwargs={
            "timeout": settings.llm_timeout,
        },
    )

    context_builder = RAGContextBuilder(
        max_context_chars=args.max_context_chars,
        max_sources=5,
    )

    store = await RunbookVectorStore.create(
        embedding_client=embedding_client,
    )

    passed = 0

    failed = 0

    llm_calls = 0

    insufficient_context = 0

    total_successful_latency = 0.0

    queries = args.query or DEFAULT_QUERIES

    try:

        print("AIOps Assistant - RAG Integration Test")

        print(
            "Database:",
            store.settings.database,
        )

        print(
            "Stored chunks:",
            await store.document_count(),
        )

        print("Model:", settings.llm_model)

        print("Top K:", args.top_k)

        print(
            "Minimum similarity:",
            args.min_similarity,
        )

        print(
            "Maximum context characters:",
            args.max_context_chars,
        )

        chain = RAGChain(
            vector_store=store,
            chat_model=chat_model,
            context_builder=context_builder,
        )

        for question in queries:

            try:

                response = await execute_question(
                    chain=chain,
                    store=store,
                    question=question,
                    args=args,
                )

                passed += 1

                total_successful_latency += (
                    response.latency_ms
                )

                if response.llm_used:

                    llm_calls += 1

                if (
                    response.status
                    == "INSUFFICIENT_CONTEXT"
                ):

                    insufficient_context += 1

            except RAGGenerationError as exc:

                failed += 1

                print(
                    f"\nGENERATION FAILED: {exc}"
                )

            except Exception as exc:

                failed += 1

                print(
                    f"\nTEST FAILED: "
                    f"{type(exc).__name__}"
                )

                print(
                    "Check local application or "
                    "Ollama logs for infrastructure errors."
                )

        print("\n" + "=" * 70)

        print("RAG TEST SUMMARY")

        print("=" * 70)

        print("Total questions:", len(queries))

        print("Passed:", passed)

        print("Failed:", failed)

        print(
            "LLM used in passed responses:",
            llm_calls,
        )

        print(
            "Insufficient-context responses:",
            insufficient_context,
        )

        if passed:

            average_latency = (
                total_successful_latency / passed
            )

            print(
                f"Average successful latency: "
                f"{average_latency:.2f} ms"
            )

        return 1 if failed else 0

    finally:

        await store.close()

        print("\nDatabase connections closed")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="End-to-end RAG integration testing"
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
        "--min-similarity",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=6000,
    )

    parser.add_argument(
        "--expect-status",
        choices=[
            "ANSWERED",
            "INSUFFICIENT_CONTEXT",
        ],
    )

    parser.add_argument(
        "--expect-no-llm",
        action="store_true",
    )

    args = parser.parse_args()

    if not 0.0 <= args.min_similarity <= 1.0:

        parser.error(
            "--min-similarity must be between 0 and 1"
        )

    if args.max_context_chars < 2:

        parser.error(
            "--max-context-chars must be at least 2"
        )

    raise SystemExit(
        asyncio.run(main(args))
    )
