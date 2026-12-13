"""Tests for RAG pipeline components."""

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.rag.chunker import chunk_documents
from app.rag.loader import discover_files, load_pdf_text
from app.rag.vector_store import (
    build_source_manifest,
    get_or_build_vector_store,
    save_manifest,
    sources_changed,
)


class TestDocumentDiscovery:
    """Tests for auto-discovery of data files."""

    def test_discover_pdf_files(self, test_settings, sample_transcript_pdf):
        files = discover_files(test_settings.data_transcripts_dir, (".pdf",))
        assert len(files) == 1
        assert files[0].name == "Q3_FY2026_Earnings_Call.pdf"

    def test_discover_empty_directory(self, test_settings):
        files = discover_files(test_settings.data_reports_dir, (".pdf",))
        assert files == []


class TestPDFLoading:
    """Tests for PDF text extraction."""

    def test_load_pdf_text(self, sample_transcript_pdf):
        text = load_pdf_text(sample_transcript_pdf)
        assert "Earnings Call" in text
        assert "AI" in text


class TestChunking:
    """Tests for document chunking."""

    def test_chunk_documents(self, test_settings):
        docs = [
            Document(page_content="A" * 2500, metadata={"source": "test.pdf"}),
        ]
        chunks = chunk_documents(docs, test_settings)
        assert len(chunks) >= 2
        assert all("chunk_index" in c.metadata for c in chunks)


class TestVectorStoreManifest:
    """Tests for FAISS index change detection."""

    def test_build_manifest(self, test_settings, sample_transcript_pdf):
        manifest = build_source_manifest(test_settings.data_transcripts_dir)
        assert "Q3_FY2026_Earnings_Call.pdf" in manifest
        assert "hash" in manifest["Q3_FY2026_Earnings_Call.pdf"]

    def test_sources_changed_detection(self):
        stored = {"a.pdf": {"hash": "abc", "mtime": 1, "size": 100}}
        current = {"a.pdf": {"hash": "abc", "mtime": 1, "size": 100}}
        assert sources_changed(current, stored) is False

        changed = {"a.pdf": {"hash": "xyz", "mtime": 2, "size": 100}}
        assert sources_changed(changed, stored) is True

    def test_save_and_load_manifest(self, test_settings, sample_transcript_pdf):
        manifest = build_source_manifest(test_settings.data_transcripts_dir)
        save_manifest(test_settings.vectorstore_dir, manifest)
        manifest_path = test_settings.vectorstore_dir / "source_manifest.json"
        assert manifest_path.exists()
        loaded = json.loads(manifest_path.read_text())
        assert loaded == manifest


class TestVectorStoreBuild:
    """Tests for FAISS index building with mocked embeddings."""

    @patch("app.rag.vector_store.get_embeddings")
    @patch("app.rag.vector_store.FAISS")
    def test_get_or_build_vector_store(
        self, mock_faiss, mock_embeddings, test_settings, sample_transcript_pdf
    ):
        mock_embeddings.return_value = MagicMock()
        mock_store = MagicMock()
        mock_faiss.from_documents.return_value = mock_store

        store = get_or_build_vector_store(test_settings)
        assert store is mock_store
        mock_faiss.from_documents.assert_called_once()

    def test_missing_transcripts_raises(self, test_settings):
        with pytest.raises(FileNotFoundError, match="No earnings call transcript"):
            get_or_build_vector_store(test_settings)
