import unittest

from pathlib import Path

from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from app.rag.document_loader import (
    RunbookDocumentLoader,
)


class TestDocumentLoader(unittest.TestCase):

    def setUp(self):

        self.temp_directory = TemporaryDirectory()

        self.addCleanup(
            self.temp_directory.cleanup
        )

        self.knowledge_dir = Path(
            self.temp_directory.name
        )

        self.loader = RunbookDocumentLoader(
            knowledge_dir=self.knowledge_dir
        )

    def create_file(
        self,
        file_name: str,
        content: str,
    ) -> Path:

        file_path = (
            self.knowledge_dir
            / file_name
        )

        file_path.write_text(
            content,
            encoding="utf-8",
        )

        return file_path

    def test_load_valid_document(self):

        content = (
            "FX service timeout investigation."
        )

        self.create_file(
            "fx-runbook.txt",
            content,
        )

        documents = self.loader.load_file(
            "fx-runbook.txt"
        )

        self.assertEqual(
            len(documents),
            1,
        )

        self.assertIsInstance(
            documents[0],
            Document,
        )

        self.assertEqual(
            documents[0].page_content,
            content,
        )

    def test_utf8_content(self):

        content = (
            "Payment amount: €500. "
            "Currency conversion: ₹1000."
        )

        self.create_file(
            "currency-runbook.txt",
            content,
        )

        documents = self.loader.load_file(
            "currency-runbook.txt"
        )

        self.assertEqual(
            documents[0].page_content,
            content,
        )

    def test_metadata_enrichment(self):

        self.create_file(
            "fx-runbook.txt",
            "Investigate FX timeout",
        )

        documents = self.loader.load_file(
            "fx-runbook.txt"
        )

        metadata = documents[0].metadata

        self.assertEqual(
            metadata["source"],
            "fx-runbook.txt",
        )

        self.assertEqual(
            metadata["document_id"],
            "fx-runbook",
        )

        self.assertEqual(
            metadata["document_type"],
            "runbook",
        )

        self.assertEqual(
            metadata["data_source"],
            "LOCAL_RUNBOOK",
        )

    def test_missing_file(self):

        with self.assertRaises(
            FileNotFoundError
        ):

            self.loader.load_file(
                "missing.txt"
            )

    def test_empty_document(self):

        self.create_file(
            "empty.txt",
            "   \n   ",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Document content is empty",
        ):

            self.loader.load_file(
                "empty.txt"
            )

    def test_unsupported_extension(self):

        self.create_file(
            "document.csv",
            "service,status",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported document type",
        ):

            self.loader.load_file(
                "document.csv"
            )

    def test_path_traversal(self):

        with self.assertRaisesRegex(
            ValueError,
            "Invalid document file name",
        ):

            self.loader.load_file(
                "../outside.txt"
            )

    def test_absolute_path(self):

        file_path = self.create_file(
            "runbook.txt",
            "Test content",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid document file name",
        ):

            self.loader.load_file(
                str(file_path)
            )

    def test_hidden_file(self):

        self.create_file(
            ".hidden.txt",
            "Hidden document",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid document file name",
        ):

            self.loader.load_file(
                ".hidden.txt"
            )

    def test_symbolic_link(self):

        target = self.create_file(
            "target.txt",
            "Target document content",
        )

        link = (
            self.knowledge_dir
            / "link.txt"
        )

        try:

            link.symlink_to(
                target
            )

        except (OSError, NotImplementedError):

            self.skipTest(
                "Symbolic links not supported"
            )

        with self.assertRaisesRegex(
            ValueError,
            "Symbolic links are not supported",
        ):

            self.loader.load_file(
                "link.txt"
            )

    def test_maximum_file_size(self):

        self.loader.MAX_FILE_BYTES = 10

        self.create_file(
            "large.txt",
            "A" * 20,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Document exceeds maximum allowed size",
        ):

            self.loader.load_file(
                "large.txt"
            )

    def test_load_all_documents(self):

        self.create_file(
            "payment-runbook.txt",
            "Payment investigation procedure",
        )

        self.create_file(
            "fx-runbook.txt",
            "FX investigation procedure",
        )

        self.create_file(
            "ignored.csv",
            "This file should be ignored",
        )

        self.create_file(
            ".hidden.txt",
            "This file should also be ignored",
        )

        documents = self.loader.load_all()

        self.assertEqual(
            len(documents),
            2,
        )

        sources = [
            document.metadata["source"]
            for document in documents
        ]

        self.assertEqual(
            sources,
            [
                "fx-runbook.txt",
                "payment-runbook.txt",
            ],
        )

    def test_empty_directory(self):

        documents = self.loader.load_all()

        self.assertEqual(
            documents,
            [],
        )

    def test_invalid_knowledge_directory(self):

        invalid_directory = (
            self.knowledge_dir
            / "missing-directory"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Knowledge directory does not exist",
        ):

            RunbookDocumentLoader(
                knowledge_dir=invalid_directory,
            )


if __name__ == "__main__":

    unittest.main()
