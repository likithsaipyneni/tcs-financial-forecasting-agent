"""FAISS vector store with document and embedding-model change detection."""

import hashlib
import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import Settings
from app.rag.chunker import chunk_documents
from app.rag.embeddings import get_embeddings
from app.rag.loader import load_transcript_documents
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

MANIFEST_FILENAME = "source_manifest.json"
INDEX_DIRNAME = "transcripts_faiss"


def _compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of file contents."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def build_source_manifest(
    directory: Path,
    settings: Settings | None = None,
) -> dict[str, dict[str, str | int]]:
    """Build a manifest of source PDFs with SHA-256 hash, mtime, and embedding signature."""
    manifest: dict[str, dict[str, str | int]] = {}
    if not directory.exists():
        return manifest

    for pdf_path in sorted(directory.glob("*.pdf")):
        stat = pdf_path.stat()
        manifest[pdf_path.name] = {
            "hash": _compute_file_hash(pdf_path),
            "mtime": int(stat.st_mtime),
            "size": stat.st_size,
        }

    if settings is not None and manifest:
        provider = (settings.embedding_provider or "huggingface").strip().lower()
        model = (
            settings.gemini_embedding_model
            if provider == "gemini"
            else settings.embedding_model
        )
        manifest["__embedding__"] = {"provider": provider, "model": model}

    return manifest


def _manifest_path(vectorstore_dir: Path) -> Path:
    return vectorstore_dir / MANIFEST_FILENAME


def _index_path(vectorstore_dir: Path) -> Path:
    return vectorstore_dir / INDEX_DIRNAME


def load_manifest(vectorstore_dir: Path) -> dict[str, dict[str, str | int]]:
    """Load persisted source manifest if it exists."""
    path = _manifest_path(vectorstore_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Corrupt manifest file; will rebuild index")
        return {}


def save_manifest(vectorstore_dir: Path, manifest: dict) -> None:
    """Persist source manifest to disk."""
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    _manifest_path(vectorstore_dir).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def sources_changed(
    current: dict[str, dict[str, str | int]],
    stored: dict[str, dict[str, str | int]],
) -> bool:
    """Return True if source documents or embedding configuration differ from stored manifest."""
    return current != stored


def build_vector_store(
    documents: list[Document],
    settings: Settings,
) -> FAISS:
    """Build a new FAISS vector store from documents."""
    if not documents:
        raise RuntimeError("No documents available to build vector store")

    try:
        chunks = chunk_documents(documents, settings)
        embeddings = get_embeddings(settings)
        return FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise RuntimeError(f"Failed to build FAISS index: {exc}") from exc


def save_vector_store(vector_store: FAISS, vectorstore_dir: Path) -> None:
    """Persist FAISS index to disk."""
    index_dir = _index_path(vectorstore_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_dir))
    logger.info("Saved FAISS index to %s", index_dir)


def load_vector_store(settings: Settings) -> FAISS | None:
    """Load persisted FAISS index if available."""
    index_dir = _index_path(settings.vectorstore_dir)
    if not index_dir.exists():
        return None

    try:
        embeddings = get_embeddings(settings)
        return FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        logger.error("Failed to load FAISS index: %s", exc)
        return None


def get_or_build_vector_store(settings: Settings) -> FAISS:
    """Return existing FAISS index or rebuild when source documents or embeddings change."""
    transcripts_dir = settings.data_transcripts_dir
    current_manifest = build_source_manifest(transcripts_dir, settings)
    stored_manifest = load_manifest(settings.vectorstore_dir)

    pdf_entries = {k: v for k, v in current_manifest.items() if k != "__embedding__"}
    if not pdf_entries:
        raise FileNotFoundError(
            f"No earnings call transcript PDFs found in {transcripts_dir}. "
            "Please add transcript PDFs to data/transcripts/."
        )

    index_exists = _index_path(settings.vectorstore_dir).exists()
    if index_exists and not sources_changed(current_manifest, stored_manifest):
        store = load_vector_store(settings)
        if store is not None:
            logger.info("Reusing existing FAISS index")
            return store
        logger.warning("Index load failed; rebuilding")

    logger.info("Building FAISS index from transcript documents")
    documents = load_transcript_documents(transcripts_dir)
    if not documents:
        raise FileNotFoundError(
            "Transcript PDFs were found but none could be loaded successfully."
        )

    store = build_vector_store(documents, settings)
    save_vector_store(store, settings.vectorstore_dir)
    save_manifest(settings.vectorstore_dir, current_manifest)
    return store


def similarity_search(
    vector_store: FAISS,
    query: str,
    top_k: int = 8,
) -> list[Document]:
    """Perform similarity search against the vector store."""
    return vector_store.similarity_search(query, k=top_k)
