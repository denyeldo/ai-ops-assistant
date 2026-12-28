from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)


class RunbookDocumentChunker:

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):

        if chunk_size <= 0:

            raise ValueError(
                "Chunk size must be greater than zero"
            )

        if (
            chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):

            raise ValueError(
                "Chunk overlap must be non-negative "
                "and smaller than chunk size"
            )

        self.chunk_size = chunk_size

        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                " ",
                "",
            ],
            keep_separator=True,
            is_separator_regex=False,
            add_start_index=True,
            strip_whitespace=False,
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:

        result: list[Document] = []

        seen_document_ids: set[str] = set()

        for document in documents:

            document_id = document.metadata.get(
                "document_id"
            )

            source = document.metadata.get(
                "source"
            )

            if (
                not isinstance(document_id, str)
                or not document_id.strip()
            ):

                raise ValueError(
                    "Document ID is required"
                )

            if (
                not isinstance(source, str)
                or not source.strip()
            ):

                raise ValueError(
                    "Document source is required"
                )

            if document_id in seen_document_ids:

                raise ValueError(
                    "Duplicate document ID"
                )

            seen_document_ids.add(
                document_id
            )

            if not document.page_content.strip():

                raise ValueError(
                    "Cannot split an empty document"
                )

            chunks = self.text_splitter.split_documents(
                [document]
            )

            chunk_index = 0

            for chunk in chunks:

                if not chunk.page_content.strip():

                    continue

                start_index = chunk.metadata.get(
                    "start_index"
                )

                if (
                    not isinstance(start_index, int)
                    or start_index < 0
                ):

                    raise ValueError(
                        "Invalid chunk start index"
                    )

                chunk_length = len(
                    chunk.page_content
                )

                end_index = (
                    start_index + chunk_length
                )

                original_content = (
                    document.page_content[
                        start_index:end_index
                    ]
                )

                if original_content != chunk.page_content:

                    raise ValueError(
                        "Chunk content does not match source"
                    )

                if chunk_length > self.chunk_size:

                    raise ValueError(
                        "Chunk exceeds configured size"
                    )

                chunk_id = (
                    f"{document_id}:{chunk_index}"
                )

                metadata = {
                    **chunk.metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "chunk_length": chunk_length,
                    "start_index": start_index,
                    "end_index": end_index,
                }

                result.append(
                    Document(
                        id=chunk_id,
                        page_content=chunk.page_content,
                        metadata=metadata,
                    )
                )

                chunk_index += 1

        return result
