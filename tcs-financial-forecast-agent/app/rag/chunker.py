"""Text chunking for RAG pipeline."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings


def create_text_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    """
    Create a recursive character text splitter from settings.

    Args:
        settings: Application settings.

    Returns:
        Configured RecursiveCharacterTextSplitter.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """
    Split documents into smaller chunks for embedding.

    Args:
        documents: Source documents.
        settings: Application settings.

    Returns:
        Chunked documents with preserved metadata.
    """
    if not documents:
        return []

    splitter = create_text_splitter(settings)
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    return chunks
