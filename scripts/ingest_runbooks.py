import asyncio
import time

from pathlib import Path

from app.config.settings import get_settings

from app.clients.embedding_client import EmbeddingClient

from app.rag.document_loader import RunbookDocumentLoader
from app.rag.document_chunker import RunbookDocumentChunker
from app.rag.vector_store import RunbookVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


async def main() -> None:

    start_time = time.perf_counter()

    print("=" * 60)
    print("AIOps Assistant - Runbook Ingestion")
    print("=" * 60)

    settings = get_settings()

    print("\nKnowledge directory:")
    print(KNOWLEDGE_DIR)

    # Step 1: Initialize the document loader

    loader = RunbookDocumentLoader(
        knowledge_dir=KNOWLEDGE_DIR,
    )

    # Step 2: Load all documents

    documents = loader.load_all()

    if not documents:

        raise ValueError(
            "No runbook documents found"
        )

    print("\nDocuments loaded:", len(documents))

    for document in documents:

        print(
            "Source:",
            document.metadata.get("source"),
            "| Characters:",
            len(document.page_content),
        )

    # Step 3: Initialize the document chunker

    chunker = RunbookDocumentChunker(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # Step 4: Split documents into chunks

    chunks = chunker.split_documents(
        documents
    )

    if not chunks:

        raise ValueError(
            "No document chunks generated"
        )

    print("\nChunks generated:", len(chunks))

    for chunk in chunks:

        print(
            "Chunk ID:", chunk.id,
            "| Characters:", len(chunk.page_content),
        )

    # Step 5: Initialize the embedding client

    embedding_client = EmbeddingClient(
        settings=settings,
    )

    print("\nEmbedding client initialized")

    # Step 6: Initialize the PostgreSQL vector store

    store = await RunbookVectorStore.create(
        embedding_client=embedding_client,
    )

    try:

        print("PostgreSQL vector store initialized")

        before_count = await store.document_count()

        print(
            "\nExisting stored chunks:",
            before_count,
        )

        # Step 7: Generate embeddings and persist

        print("\nPersisting document chunks...")

        ingestion_start = time.perf_counter()

        document_ids = await store.add_documents(
            documents=chunks,
        )

        ingestion_time = (
            time.perf_counter() - ingestion_start
        ) * 1000

        expected_ids = {
            chunk.id for chunk in chunks
        }

        if (
            len(document_ids) != len(chunks)
            or set(document_ids) != expected_ids
        ):

            raise RuntimeError(
                "Stored document IDs do not match "
                "the generated chunk IDs"
            )

        # Step 8: Verify persisted documents

        saved_documents = await store.get_documents(
            document_ids=document_ids,
        )

        saved_by_id = {
            document.id: document
            for document in saved_documents
        }

        for chunk in chunks:

            saved_document = saved_by_id.get(
                chunk.id
            )

            if saved_document is None:

                raise RuntimeError(
                    f"Stored chunk not found: {chunk.id}"
                )

            if (
                saved_document.page_content
                != chunk.page_content
            ):

                raise RuntimeError(
                    f"Stored content mismatch: {chunk.id}"
                )

            if (
                saved_document.metadata
                != chunk.metadata
            ):

                raise RuntimeError(
                    f"Stored metadata mismatch: {chunk.id}"
                )

        after_count = await store.document_count()

        # Step 9: Display ingestion summary

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        print("\n" + "=" * 60)

        print("INGESTION COMPLETED")

        print("=" * 60)

        print("Documents loaded:", len(documents))

        print("Chunks generated:", len(chunks))

        print("Chunks processed:", len(document_ids))

        print("Chunks verified:", len(saved_documents))

        print("Previous stored count:", before_count)

        print("Current stored count:", after_count)

        print(
            "Net change in stored count:",
            after_count - before_count,
        )

        print(
            f"Ingestion latency: {ingestion_time:.2f} ms"
        )

        print(
            f"Total execution time: {total_time:.2f} ms"
        )

        print("Persistence verification: PASSED")

    finally:

        await store.close()

        print("\nDatabase connections closed")


if __name__ == "__main__":

    asyncio.run(main())
