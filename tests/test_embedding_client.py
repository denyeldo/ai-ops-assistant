import unittest

from types import SimpleNamespace

from unittest.mock import (
    AsyncMock,
    call,
    patch,
)

from app.clients.embedding_client import (
    EmbeddingClient,
    EmbeddingResponseError,
)


class TestEmbeddingClient(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.settings = SimpleNamespace(
            llm_base_url="http://127.0.0.1:11436/",
            llm_timeout=120.0,
        )

        self.patcher = patch(
            "app.clients.embedding_client.OllamaEmbeddings"
        )

        self.mock_constructor = (
            self.patcher.start()
        )

        self.addCleanup(
            self.patcher.stop
        )

        self.mock_model = (
            self.mock_constructor.return_value
        )

        self.mock_model.embed_query.return_value = [
            0.1,
            0.2,
            0.3,
        ]

        self.mock_model.embed_documents.side_effect = (
            lambda texts: [
                [0.1, 0.2, 0.3]
                for _ in texts
            ]
        )

        self.mock_model.aembed_query = AsyncMock(
            return_value=[
                0.1,
                0.2,
                0.3,
            ]
        )

        self.mock_model.aembed_documents = AsyncMock(
            side_effect=lambda texts: [
                [0.1, 0.2, 0.3]
                for _ in texts
            ]
        )

        self.client = EmbeddingClient(
            settings=self.settings,
            model="nomic-embed-text",
            expected_dimensions=3,
            batch_size=2,
        )

    def test_model_configuration(self):

        self.mock_constructor.assert_called_once_with(
            model="nomic-embed-text",
            base_url="http://127.0.0.1:11436",
            client_kwargs={
                "timeout": 120.0,
            },
        )

    def test_query_prefix(self):

        vector = self.client.embed_query(
            "FX service timeout"
        )

        self.mock_model.embed_query.assert_called_once_with(
            "search_query: FX service timeout"
        )

        self.assertEqual(
            vector,
            [0.1, 0.2, 0.3],
        )

    def test_document_prefix(self):

        vectors = self.client.embed_documents(
            [
                "Review FX logs",
                "Verify booking status",
            ]
        )

        self.mock_model.embed_documents.assert_called_once_with(
            [
                "search_document: Review FX logs",
                "search_document: Verify booking status",
            ]
        )

        self.assertEqual(
            len(vectors),
            2,
        )

    def test_batching_and_result_order(self):

        self.mock_model.embed_documents.side_effect = [

            [
                [1.0, 0.1, 0.2],
                [2.0, 0.1, 0.2],
            ],

            [
                [3.0, 0.1, 0.2],
                [4.0, 0.1, 0.2],
            ],

            [
                [5.0, 0.1, 0.2],
            ],
        ]

        vectors = self.client.embed_documents(
            [
                "Document 1",
                "Document 2",
                "Document 3",
                "Document 4",
                "Document 5",
            ]
        )

        self.assertEqual(
            self.mock_model.embed_documents.call_args_list,
            [
                call(
                    [
                        "search_document: Document 1",
                        "search_document: Document 2",
                    ]
                ),
                call(
                    [
                        "search_document: Document 3",
                        "search_document: Document 4",
                    ]
                ),
                call(
                    [
                        "search_document: Document 5",
                    ]
                ),
            ],
        )

        self.assertEqual(
            len(vectors),
            5,
        )

        self.assertEqual(
            [
                vector[0]
                for vector in vectors
            ],
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
            ],
        )

    def test_empty_document_list(self):

        vectors = self.client.embed_documents(
            []
        )

        self.assertEqual(
            vectors,
            [],
        )

        self.mock_model.embed_documents.assert_not_called()

    def test_empty_query(self):

        with self.assertRaises(
            ValueError
        ):

            self.client.embed_query(
                "   "
            )

        self.mock_model.embed_query.assert_not_called()

    def test_invalid_document_input(self):

        with self.assertRaises(
            ValueError
        ):

            self.client.embed_documents(
                [
                    "Valid document",
                    "",
                ]
            )

        self.mock_model.embed_documents.assert_not_called()

    def test_dimension_mismatch(self):

        self.mock_model.embed_query.return_value = [
            0.1,
            0.2,
        ]

        with self.assertRaisesRegex(
            EmbeddingResponseError,
            "Expected 3 dimensions",
        ):

            self.client.embed_query(
                "FX timeout"
            )

    def test_invalid_numeric_values(self):

        invalid_vectors = [

            [
                float("nan"),
                0.2,
                0.3,
            ],

            [
                float("inf"),
                0.2,
                0.3,
            ],

            [
                float("-inf"),
                0.2,
                0.3,
            ],

            [
                "invalid",
                0.2,
                0.3,
            ],

            [
                True,
                0.2,
                0.3,
            ],
        ]

        for vector in invalid_vectors:

            with self.subTest(
                vector=vector
            ):

                self.mock_model.embed_query.return_value = (
                    vector
                )

                with self.assertRaises(
                    EmbeddingResponseError
                ):

                    self.client.embed_query(
                        "FX timeout"
                    )

    def test_zero_vector(self):

        self.mock_model.embed_query.return_value = [
            0.0,
            0.0,
            0.0,
        ]

        with self.assertRaisesRegex(
            EmbeddingResponseError,
            "only zero values",
        ):

            self.client.embed_query(
                "FX timeout"
            )

    def test_invalid_vector_type(self):

        self.mock_model.embed_query.return_value = (
            "invalid embedding"
        )

        with self.assertRaisesRegex(
            EmbeddingResponseError,
            "Embedding must be a list",
        ):

            self.client.embed_query(
                "FX timeout"
            )

    def test_response_count_mismatch(self):

        self.mock_model.embed_documents.side_effect = None

        self.mock_model.embed_documents.return_value = [
            [0.1, 0.2, 0.3]
        ]

        with self.assertRaisesRegex(
            EmbeddingResponseError,
            "response count does not match",
        ):

            self.client.embed_documents(
                [
                    "Document 1",
                    "Document 2",
                ]
            )

    def test_non_nomic_model_has_no_prefix(self):

        client = EmbeddingClient(
            settings=self.settings,
            model="other-embedding-model",
            expected_dimensions=3,
            batch_size=2,
        )

        client.embed_query(
            "FX timeout"
        )

        self.mock_model.embed_query.assert_called_once_with(
            "FX timeout"
        )

        client.embed_documents(
            ["Review logs"]
        )

        self.mock_model.embed_documents.assert_called_once_with(
            ["Review logs"]
        )

    def test_invalid_configuration(self):

        invalid_settings = [
            (0, 2),
            (-1, 2),
            (3, 0),
            (3, -1),
        ]

        for dimensions, batch_size in invalid_settings:

            with self.subTest(
                dimensions=dimensions,
                batch_size=batch_size,
            ):

                with self.assertRaises(
                    ValueError
                ):

                    EmbeddingClient(
                        settings=self.settings,
                        expected_dimensions=dimensions,
                        batch_size=batch_size,
                    )

    def test_provider_failure_propagates(self):

        self.mock_model.embed_query.side_effect = (
            ConnectionError(
                "Embedding server unavailable"
            )
        )

        with self.assertRaises(
            ConnectionError
        ):

            self.client.embed_query(
                "FX timeout"
            )

    async def test_async_query(self):

        vector = await self.client.aembed_query(
            "FX timeout"
        )

        self.mock_model.aembed_query.assert_awaited_once_with(
            "search_query: FX timeout"
        )

        self.assertEqual(
            vector,
            [0.1, 0.2, 0.3],
        )

    async def test_async_document_batching(self):

        vectors = await self.client.aembed_documents(
            [
                "Document 1",
                "Document 2",
                "Document 3",
            ]
        )

        self.assertEqual(
            self.mock_model.aembed_documents.await_args_list,
            [
                call(
                    [
                        "search_document: Document 1",
                        "search_document: Document 2",
                    ]
                ),

                call(
                    [
                        "search_document: Document 3",
                    ]
                ),
            ],
        )

        self.assertEqual(
            len(vectors),
            3,
        )

    async def test_async_empty_documents(self):

        vectors = await self.client.aembed_documents(
            []
        )

        self.assertEqual(
            vectors,
            [],
        )

        self.mock_model.aembed_documents.assert_not_awaited()

    async def test_async_dimension_mismatch(self):

        self.mock_model.aembed_query.return_value = [
            0.1,
            0.2,
        ]

        with self.assertRaises(
            EmbeddingResponseError
        ):

            await self.client.aembed_query(
                "FX timeout"
            )

    async def test_async_response_count_mismatch(self):

        self.mock_model.aembed_documents.side_effect = None

        self.mock_model.aembed_documents.return_value = [
            [0.1, 0.2, 0.3]
        ]

        with self.assertRaises(
            EmbeddingResponseError
        ):

            await self.client.aembed_documents(
                [
                    "Document 1",
                    "Document 2",
                ]
            )


if __name__ == "__main__":

    unittest.main()
