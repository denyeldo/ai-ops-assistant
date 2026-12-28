from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
)

from langchain_core.documents import Document


class RunbookDocumentLoader:

    MAX_FILE_BYTES = 1024 * 1024

    SUPPORTED_EXTENSION = ".txt"

    def __init__(
        self,
        knowledge_dir: str | Path,
    ):

        self.knowledge_dir = Path(
            knowledge_dir
        ).resolve()

        if not self.knowledge_dir.is_dir():

            raise ValueError(
                "Knowledge directory does not exist"
            )

    def load_file(
        self,
        file_name: str,
    ) -> list[Document]:

        requested_path = Path(
            file_name
        )

        if (
            requested_path.is_absolute()
            or len(requested_path.parts) != 1
            or requested_path.name.startswith(".")
        ):

            raise ValueError(
                "Invalid document file name"
            )

        if (
            requested_path.suffix
            != self.SUPPORTED_EXTENSION
        ):

            raise ValueError(
                "Unsupported document type"
            )

        file_path = (
            self.knowledge_dir
            / requested_path
        )

        if file_path.is_symlink():

            raise ValueError(
                "Symbolic links are not supported"
            )

        if not file_path.is_file():

            raise FileNotFoundError(
                "Requested document does not exist"
            )

        if (
            file_path.stat().st_size
            > self.MAX_FILE_BYTES
        ):

            raise ValueError(
                "Document exceeds maximum allowed size"
            )

        loader = TextLoader(
            file_path=str(file_path),
            encoding="utf-8",
            autodetect_encoding=False,
        )

        documents = loader.load()

        if not documents:

            raise ValueError(
                "No document content was loaded"
            )

        for document in documents:

            if not document.page_content.strip():

                raise ValueError(
                    "Document content is empty"
                )

            document.metadata.update(
                {
                    "source": file_path.name,
                    "document_id": file_path.stem,
                    "document_type": "runbook",
                    "data_source": "LOCAL_RUNBOOK",
                }
            )

        return documents

    def load_all(self) -> list[Document]:

        documents: list[Document] = []

        for file_path in sorted(
            self.knowledge_dir.iterdir()
        ):

            if file_path.name.startswith("."):

                continue

            if (
                file_path.suffix
                != self.SUPPORTED_EXTENSION
            ):

                continue

            documents.extend(
                self.load_file(
                    file_path.name
                )
            )

        return documents
