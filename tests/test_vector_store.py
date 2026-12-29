import os
import unittest

from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config.vector_settings import get_vector_settings
from app.rag.vector_store import RunbookVectorStore


class FixedTestEmbeddings(Embeddings):

    DIMENSIONS = 768

    def _generate_vector(
        self,
        text: str,
    ) -> list[float]:

        vector = [0.0] * self.DIMENSIONS

        text = text.lower()

        if "fx" in text:

            vector[0] = 1.0

        elif "payment" in text:

            vector[0] = 0.8
            vector[1] = 0.6

        elif "database" in text:

            vector[1] = 1.0

        else:

            vector[2] = 1.0

        return vector

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [
            self._generate_vector(text)
            for text in texts
        ]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        return self._generate_vector(text)

    async def aembed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return self.embed_documents(texts)

    async def aembed_query(
        self,
        text: str,
    ) -> list[float]:

        return self.embed_query(text)


@unittest.skipUnless(
    os.getenv("RUN_PGVECTOR_TESTS") == "1",
    "Enable PostgreSQL integration tests explicitly",
)
class TestRunbookVectorStore(
    unittest.IsolatedAsyncioTestCase
):

    async def asyncSetUp(self):

        self.document_ids: set[str] = set()

        self.embedding_client = FixedTestEmbeddings()

        self.settings = get_vector_settings().model_copy(
            update={
                "table": "runbook_chunks_test",
            }
        )

        self.store = await RunbookVectorStore.create(
            embedding_client=self.embedding_client,
            settings=self.settings,
        )

        self.addAsyncCleanup(
            self.store.close
        )

        existing_count = await self.store.document_count()

        self.assertEqual(
            existing_count,
            0,
            "Integration test table must be empty",
        )

        self.addAsyncCleanup(
            self._cleanup_documents
        )

    async def _cleanup_documents(self):

        if self.document_ids:

            await self.store.delete_documents(
                document_ids=list(self.document_ids),
            )

    def _create_document(
        self,
        content: str,
        document_id: str | None = None,
    ) -> Document:

        document_id = (
            document_id or f"test:{uuid4()}"
        )

        self.document_ids.add(
            document_id
        )

        return Document(
            id=document_id,
            page_content=content,
            metadata={
                "chunk_id": document_id,
                "document_id": "integration-test",
                "source": "integration-test.txt",
                "chunk_index": 0,
                "document_type": "runbook",
            },
        )

    async def test_add_and_get_document(self):

        document = self._create_document(
            "FX booking timeout investigation"
        )

        ids = await self.store.add_documents(
            [document]
        )

        self.assertEqual(
            ids,
            [document.id],
        )

        saved = await self.store.get_documents(
            [document.id]
        )

        self.assertEqual(len(saved), 1)

        self.assertEqual(
            saved[0].id,
            document.id,
        )

        self.assertEqual(
            saved[0].page_content,
            document.page_content,
        )

        self.assertEqual(
            saved[0].metadata,
            document.metadata,
        )

    async def test_document_count(self):

        documents = [
            self._create_document(
                "FX timeout investigation"
            ),

            self._create_document(
                "Database outage investigation"
            ),
        ]

        await self.store.add_documents(
            documents
        )

        count = await self.store.document_count()

        self.assertEqual(count, 2)

    async def test_upsert_existing_document(self):

        original = self._create_document(
            "FX timeout investigation"
        )

        await self.store.add_documents(
            [original]
        )

        updated = self._create_document(
            content="FX timeout investigation updated",
            document_id=original.id,
        )

        await self.store.add_documents(
            [updated]
        )

        self.assertEqual(
            await self.store.document_count(),
            1,
        )

        saved = await self.store.get_documents(
            [original.id]
        )

        self.assertEqual(len(saved), 1)

        self.assertEqual(
            saved[0].page_content,
            updated.page_content,
        )

    async def test_similarity_search(self):

        fx_document = self._create_document(
            "FX booking timeout"
        )

        payment_document = self._create_document(
            "Payment failure investigation"
        )

        database_document = self._create_document(
            "Database connection failure"
        )

        await self.store.add_documents(
            [
                fx_document,
                payment_document,
                database_document,
            ]
        )

        results = await self.store.similarity_search(
            query="FX timeout",
            top_k=2,
        )

        self.assertEqual(len(results), 2)

        self.assertEqual(
            results[0].id,
            fx_document.id,
        )

        self.assertEqual(
            results[1].id,
            payment_document.id,
        )

    async def test_similarity_search_with_score(self):

        fx_document = self._create_document(
            "FX booking timeout"
        )

        payment_document = self._create_document(
            "Payment failure"
        )

        database_document = self._create_document(
            "Database failure"
        )

        await self.store.add_documents(
            [
                fx_document,
                payment_document,
                database_document,
            ]
        )

        results = (
            await self.store.similarity_search_with_score(
                query="FX investigation",
                top_k=3,
            )
        )

        self.assertEqual(len(results), 3)

        self.assertEqual(
            [document.id for document, _ in results],
            [
                fx_document.id,
                payment_document.id,
                database_document.id,
            ],
        )

        distances = [
            distance
            for _, distance in results
        ]

        self.assertAlmostEqual(
            distances[0],
            0.0,
            places=5,
        )

        self.assertAlmostEqual(
            distances[1],
            0.2,
            places=5,
        )

        self.assertAlmostEqual(
            distances[2],
            1.0,
            places=5,
        )

    async def test_duplicate_ids_in_batch(self):

        document = self._create_document(
            "FX timeout"
        )

        with self.assertRaises(ValueError):

            await self.store.add_documents(
                [document, document]
            )

        self.assertEqual(
            await self.store.document_count(),
            0,
        )

    async def test_invalid_search(self):

        with self.assertRaises(ValueError):

            await self.store.similarity_search(
                query="",
                top_k=5,
            )

        with self.assertRaises(ValueError):

            await self.store.similarity_search(
                query="FX timeout",
                top_k=0,
            )

        with self.assertRaises(ValueError):

            await self.store.similarity_search(
                query="FX timeout",
                top_k=21,
            )

    async def test_delete_document(self):

        document = self._create_document(
            "FX timeout"
        )

        await self.store.add_documents(
            [document]
        )

        await self.store.delete_documents(
            [document.id]
        )

        saved = await self.store.get_documents(
            [document.id]
        )

        self.assertEqual(saved, [])

        self.assertEqual(
            await self.store.document_count(),
            0,
        )

    async def test_persistence_across_instances(self):

        document = self._create_document(
            "FX booking investigation"
        )

        await self.store.add_documents(
            [document]
        )

        another_store = (
            await RunbookVectorStore.create(
                embedding_client=self.embedding_client,
                settings=self.settings,
            )
        )

        try:

            saved = await another_store.get_documents(
                [document.id]
            )

            self.assertEqual(len(saved), 1)

            self.assertEqual(
                saved[0].page_content,
                document.page_content,
            )

            self.assertEqual(
                saved[0].metadata,
                document.metadata,
            )

        finally:

            await another_store.close()


if __name__ == "__main__":

    unittest.main()
