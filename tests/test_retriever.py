import unittest

from unittest.mock import Mock, AsyncMock

from langchain_core.documents import Document

from app.rag.vector_store import RunbookVectorStore
from app.rag.retriever import RunbookRetriever
from app.rag.scored_retriever import (
    ScoredRunbookRetriever,
)


def create_document(
    chunk_id: str,
    content: str,
) -> Document:

    return Document(
        id=chunk_id,
        page_content=content,
        metadata={
            "chunk_id": chunk_id,
            "source": "test-runbook.txt",
            "document_type": "runbook",
        },
    )


class TestRunbookRetriever(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.documents = [
            create_document(
                "FX:0",
                "FX booking timeout",
            ),
            create_document(
                "FX:1",
                "Verify original booking status",
            ),
        ]

        self.store = Mock(
            spec=RunbookVectorStore
        )

        self.store.vector_store = Mock()

        self.langchain_retriever = Mock()

        self.langchain_retriever.ainvoke = AsyncMock(
            return_value=self.documents
        )

        self.store.vector_store.as_retriever.return_value = (
            self.langchain_retriever
        )

    async def test_similarity_retrieval(self):

        retriever = RunbookRetriever(
            vector_store=self.store,
            search_type="similarity",
            top_k=3,
        )

        documents = await retriever.retrieve(
            query="  FX timeout  "
        )

        self.assertEqual(
            documents,
            self.documents,
        )

        self.store.vector_store.as_retriever.assert_called_once_with(
            search_type="similarity",
            search_kwargs={
                "k": 3,
            },
        )

        self.langchain_retriever.ainvoke.assert_awaited_once_with(
            "FX timeout"
        )

    async def test_mmr_retrieval(self):

        retriever = RunbookRetriever(
            vector_store=self.store,
            search_type="mmr",
            top_k=3,
            fetch_k=10,
            lambda_mult=0.5,
        )

        documents = await retriever.retrieve(
            query="FX investigation"
        )

        self.assertEqual(
            len(documents),
            2,
        )

        self.store.vector_store.as_retriever.assert_called_once_with(
            search_type="mmr",
            search_kwargs={
                "k": 3,
                "fetch_k": 10,
                "lambda_mult": 0.5,
            },
        )

        self.langchain_retriever.ainvoke.assert_awaited_once_with(
            "FX investigation"
        )

    def test_invalid_search_type(self):

        with self.assertRaises(ValueError):

            RunbookRetriever(
                vector_store=self.store,
                search_type="unsupported",
            )

    def test_invalid_top_k(self):

        for top_k in [0, -1, 21, True, 2.5]:

            with self.subTest(top_k=top_k):

                with self.assertRaises(ValueError):

                    RunbookRetriever(
                        vector_store=self.store,
                        top_k=top_k,
                    )

    def test_invalid_mmr_configuration(self):

        invalid_configurations = [
            {
                "top_k": 5,
                "fetch_k": 3,
            },
            {
                "fetch_k": 101,
            },
            {
                "lambda_mult": -0.1,
            },
            {
                "lambda_mult": 1.1,
            },
            {
                "lambda_mult": float("nan"),
            },
        ]

        for configuration in invalid_configurations:

            with self.subTest(
                configuration=configuration
            ):

                with self.assertRaises(ValueError):

                    RunbookRetriever(
                        vector_store=self.store,
                        search_type="mmr",
                        **configuration,
                    )

    async def test_invalid_query(self):

        retriever = RunbookRetriever(
            vector_store=self.store,
        )

        for query in ["", "   ", None]:

            with self.subTest(query=query):

                with self.assertRaises(ValueError):

                    await retriever.retrieve(
                        query
                    )

        self.langchain_retriever.ainvoke.assert_not_awaited()


class TestScoredRunbookRetriever(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.fx_document = create_document(
            "FX:0",
            "FX booking timeout",
        )

        self.payment_document = create_document(
            "PAYMENT:0",
            "Payment status investigation",
        )

        self.unrelated_document = create_document(
            "OTHER:0",
            "Unrelated information",
        )

        self.store = Mock(
            spec=RunbookVectorStore
        )

        self.store.similarity_search_with_score = (
            AsyncMock()
        )

    async def test_threshold_filtering(self):

        self.store.similarity_search_with_score.return_value = [
            (self.fx_document, 0.1),
            (self.payment_document, 0.4),
            (self.unrelated_document, 0.8),
        ]

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
            top_k=3,
            min_similarity=0.5,
        )

        result = await retriever.retrieve(
            "FX timeout"
        )

        self.assertEqual(
            result.status,
            "MATCHES_FOUND",
        )

        self.assertTrue(
            result.has_context
        )

        self.assertEqual(
            result.candidate_count,
            3,
        )

        self.assertEqual(
            result.matched_count,
            2,
        )

        self.assertEqual(
            result.rejected_count,
            1,
        )

        self.assertEqual(
            result.documents,
            [
                self.fx_document,
                self.payment_document,
            ],
        )

        self.assertAlmostEqual(
            result.matches[0].similarity,
            0.9,
        )

        self.assertAlmostEqual(
            result.matches[1].similarity,
            0.6,
        )

        self.assertEqual(
            result.matches[0].document.metadata,
            self.fx_document.metadata,
        )

        self.store.similarity_search_with_score.assert_awaited_once_with(
            query="FX timeout",
            top_k=3,
        )

    async def test_threshold_boundary(self):

        self.store.similarity_search_with_score.return_value = [
            (self.fx_document, 0.5),
        ]

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
            min_similarity=0.5,
        )

        result = await retriever.retrieve(
            "FX timeout"
        )

        self.assertEqual(
            result.matched_count,
            1,
        )

        self.assertAlmostEqual(
            result.matches[0].similarity,
            0.5,
        )

    async def test_insufficient_context(self):

        self.store.similarity_search_with_score.return_value = [
            (self.fx_document, 0.8),
            (self.payment_document, 0.9),
        ]

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
            min_similarity=0.5,
        )

        result = await retriever.retrieve(
            "Email password reset"
        )

        self.assertEqual(
            result.status,
            "INSUFFICIENT_CONTEXT",
        )

        self.assertFalse(
            result.has_context
        )

        self.assertEqual(
            result.matched_count,
            0,
        )

        self.assertEqual(
            result.rejected_count,
            2,
        )

        self.assertEqual(
            result.documents,
            [],
        )

    async def test_empty_vector_store(self):

        self.store.similarity_search_with_score.return_value = []

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
        )

        result = await retriever.retrieve(
            "FX timeout"
        )

        self.assertFalse(
            result.has_context
        )

        self.assertEqual(
            result.candidate_count,
            0,
        )

        self.assertEqual(
            result.matched_count,
            0,
        )

        self.assertEqual(
            result.rejected_count,
            0,
        )

        self.assertEqual(
            result.status,
            "INSUFFICIENT_CONTEXT",
        )

    def test_invalid_configuration(self):

        for threshold in [
            -0.1,
            1.1,
            True,
            float("nan"),
            float("inf"),
        ]:

            with self.subTest(
                threshold=threshold
            ):

                with self.assertRaises(ValueError):

                    ScoredRunbookRetriever(
                        vector_store=self.store,
                        min_similarity=threshold,
                    )

        for top_k in [0, 21, True]:

            with self.subTest(top_k=top_k):

                with self.assertRaises(ValueError):

                    ScoredRunbookRetriever(
                        vector_store=self.store,
                        top_k=top_k,
                    )

    async def test_invalid_distance(self):

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
        )

        invalid_distances = [
            -0.1,
            2.1,
            float("nan"),
            float("inf"),
        ]

        for distance in invalid_distances:

            with self.subTest(
                distance=distance
            ):

                self.store.similarity_search_with_score.return_value = [
                    (self.fx_document, distance)
                ]

                with self.assertRaises(ValueError):

                    await retriever.retrieve(
                        "FX timeout"
                    )

    async def test_invalid_query(self):

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
        )

        for query in ["", "   ", None]:

            with self.subTest(query=query):

                with self.assertRaises(ValueError):

                    await retriever.retrieve(
                        query
                    )

        self.store.similarity_search_with_score.assert_not_awaited()

    async def test_database_error_propagation(self):

        self.store.similarity_search_with_score.side_effect = (
            RuntimeError(
                "Database unavailable"
            )
        )

        retriever = ScoredRunbookRetriever(
            vector_store=self.store,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Database unavailable",
        ):

            await retriever.retrieve(
                "FX timeout"
            )


if __name__ == "__main__":

    unittest.main()
