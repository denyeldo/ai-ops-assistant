import unittest

from unittest.mock import patch

from langchain_core.documents import Document

from app.rag.document_chunker import (
    RunbookDocumentChunker,
)


class TestDocumentChunker(unittest.TestCase):

    def setUp(self):

        self.chunker = RunbookDocumentChunker(
            chunk_size=50,
            chunk_overlap=10,
        )

        self.content = (
            "FX timeout detected.\n\n"
            "Review downstream service metrics.\n\n"
            "Verify the original FX booking state.\n\n"
            "Escalate unknown transaction states."
        )

    def create_document(
        self,
        content=None,
        document_id="fx-runbook",
        source="fx-runbook.txt",
    ) -> Document:

        if content is None:

            content = self.content

        return Document(
            page_content=content,
            metadata={
                "document_id": document_id,
                "source": source,
                "document_type": "runbook",
                "data_source": "LOCAL_RUNBOOK",
            },
        )

    def test_small_document_unchanged(self):

        document = self.create_document(
            content="  Review FX logs.\n"
        )

        chunks = self.chunker.split_documents(
            [document]
        )

        self.assertEqual(
            len(chunks),
            1,
        )

        self.assertEqual(
            chunks[0].page_content,
            document.page_content,
        )

    def test_long_document_chunk_size(self):

        document = self.create_document()

        chunks = self.chunker.split_documents(
            [document]
        )

        self.assertGreater(
            len(chunks),
            1,
        )

        for chunk in chunks:

            self.assertLessEqual(
                len(chunk.page_content),
                50,
            )

    def test_character_overlap(self):

        chunker = RunbookDocumentChunker(
            chunk_size=10,
            chunk_overlap=3,
        )

        document = self.create_document(
            content="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        )

        chunks = chunker.split_documents(
            [document]
        )

        self.assertGreater(
            len(chunks),
            1,
        )

        for index in range(
            len(chunks) - 1
        ):

            current_chunk = chunks[
                index
            ].page_content

            next_chunk = chunks[
                index + 1
            ].page_content

            self.assertEqual(
                current_chunk[-3:],
                next_chunk[:3],
            )

    def test_zero_overlap(self):

        chunker = RunbookDocumentChunker(
            chunk_size=10,
            chunk_overlap=0,
        )

        document = self.create_document(
            content="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        )

        chunks = chunker.split_documents(
            [document]
        )

        reconstructed_text = "".join(
            chunk.page_content
            for chunk in chunks
        )

        self.assertEqual(
            reconstructed_text,
            document.page_content,
        )

    def test_metadata_preserved(self):

        document = self.create_document()

        chunks = self.chunker.split_documents(
            [document]
        )

        for chunk in chunks:

            self.assertEqual(
                chunk.metadata["document_id"],
                "fx-runbook",
            )

            self.assertEqual(
                chunk.metadata["source"],
                "fx-runbook.txt",
            )

            self.assertEqual(
                chunk.metadata["document_type"],
                "runbook",
            )

            self.assertEqual(
                chunk.metadata["data_source"],
                "LOCAL_RUNBOOK",
            )

        self.assertNotIn(
            "chunk_id",
            document.metadata,
        )

    def test_source_offsets(self):

        document = self.create_document()

        chunks = self.chunker.split_documents(
            [document]
        )

        for chunk in chunks:

            start = chunk.metadata[
                "start_index"
            ]

            end = chunk.metadata[
                "end_index"
            ]

            original_excerpt = (
                document.page_content[
                    start:end
                ]
            )

            self.assertGreaterEqual(
                start,
                0,
            )

            self.assertLessEqual(
                end,
                len(document.page_content),
            )

            self.assertEqual(
                original_excerpt,
                chunk.page_content,
            )

            self.assertEqual(
                end - start,
                chunk.metadata["chunk_length"],
            )

    def test_unique_chunk_ids(self):

        first_document = self.create_document(
            document_id="fx-runbook",
            source="fx-runbook.txt",
        )

        second_document = self.create_document(
            document_id="payment-runbook",
            source="payment-runbook.txt",
        )

        chunks = self.chunker.split_documents(
            [
                first_document,
                second_document,
            ]
        )

        chunk_ids = [
            chunk.id
            for chunk in chunks
        ]

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids)),
        )

        for chunk in chunks:

            self.assertEqual(
                chunk.id,
                chunk.metadata["chunk_id"],
            )

    def test_deterministic_chunk_ids(self):

        document = self.create_document()

        first_result = (
            self.chunker.split_documents(
                [document]
            )
        )

        second_result = (
            self.chunker.split_documents(
                [document]
            )
        )

        first_ids = [
            chunk.id
            for chunk in first_result
        ]

        second_ids = [
            chunk.id
            for chunk in second_result
        ]

        self.assertEqual(
            first_ids,
            second_ids,
        )

    def test_invalid_configuration(self):

        invalid_settings = [
            (0, 0),
            (-10, 0),
            (100, -1),
            (100, 100),
            (100, 150),
        ]

        for size, overlap in invalid_settings:

            with self.subTest(
                chunk_size=size,
                chunk_overlap=overlap,
            ):

                with self.assertRaises(
                    ValueError
                ):

                    RunbookDocumentChunker(
                        chunk_size=size,
                        chunk_overlap=overlap,
                    )

    def test_missing_document_id(self):

        document = Document(
            page_content="Test content",
            metadata={
                "source": "test.txt"
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Document ID is required",
        ):

            self.chunker.split_documents(
                [document]
            )

    def test_missing_document_source(self):

        document = Document(
            page_content="Test content",
            metadata={
                "document_id": "test"
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Document source is required",
        ):

            self.chunker.split_documents(
                [document]
            )

    def test_duplicate_document_ids(self):

        first_document = self.create_document()

        second_document = self.create_document()

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate document ID",
        ):

            self.chunker.split_documents(
                [
                    first_document,
                    second_document,
                ]
            )

    def test_empty_document(self):

        document = self.create_document(
            content="   \n   "
        )

        with self.assertRaisesRegex(
            ValueError,
            "Cannot split an empty document",
        ):

            self.chunker.split_documents(
                [document]
            )

    def test_empty_document_list(self):

        chunks = self.chunker.split_documents(
            []
        )

        self.assertEqual(
            chunks,
            [],
        )

    def test_invalid_start_index(self):

        document = self.create_document()

        invalid_chunk = Document(
            page_content="FX timeout",
            metadata={
                "start_index": -1,
            },
        )

        with patch.object(
            self.chunker.text_splitter,
            "split_documents",
            return_value=[invalid_chunk],
        ):

            with self.assertRaisesRegex(
                ValueError,
                "Invalid chunk start index",
            ):

                self.chunker.split_documents(
                    [document]
                )

    def test_chunk_source_mismatch(self):

        document = self.create_document()

        invalid_chunk = Document(
            page_content="Invalid text",
            metadata={
                "start_index": 0,
            },
        )

        with patch.object(
            self.chunker.text_splitter,
            "split_documents",
            return_value=[invalid_chunk],
        ):

            with self.assertRaisesRegex(
                ValueError,
                "Chunk content does not match source",
            ):

                self.chunker.split_documents(
                    [document]
                )


if __name__ == "__main__":

    unittest.main()
