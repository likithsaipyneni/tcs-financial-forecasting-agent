"""Document discovery and loading utilities."""

from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from langchain_core.documents import Document

from app.fiscal import detect_quarter_from_text
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


def discover_files(directory: Path, extensions: tuple[str, ...]) -> list[Path]:
    """Auto-discover files in a directory by extension."""
    if not directory.exists():
        logger.warning("Directory does not exist: %s", directory)
        return []

    files: list[Path] = []
    for ext in extensions:
        files.extend(directory.glob(f"*{ext}"))

    discovered = sorted(set(files))
    logger.info("Discovered %d file(s) in %s", len(discovered), directory)
    return discovered


def load_pdf_with_pymupdf(file_path: Path) -> str:
    """Extract text from a PDF using PyMuPDF."""
    try:
        with fitz.open(file_path) as doc:
            pages = [page.get_text("text") for page in doc]
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError(f"No extractable text in PDF: {file_path.name}")
        return text
    except Exception as exc:
        raise ValueError(f"Failed to read PDF {file_path.name}: {exc}") from exc


def load_pdf_with_pdfplumber(file_path: Path) -> str:
    """Extract text from a PDF using pdfplumber (fallback for table-heavy PDFs)."""
    try:
        with pdfplumber.open(file_path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError(f"No extractable text in PDF: {file_path.name}")
        return text
    except Exception as exc:
        raise ValueError(f"Failed to read PDF with pdfplumber {file_path.name}: {exc}") from exc


def load_pdf_text(file_path: Path) -> str:
    """Load PDF text with PyMuPDF, falling back to pdfplumber."""
    try:
        return load_pdf_with_pymupdf(file_path)
    except ValueError:
        logger.warning("PyMuPDF failed for %s, trying pdfplumber", file_path.name)
        return load_pdf_with_pdfplumber(file_path)


def load_transcript_documents(transcripts_dir: Path) -> list[Document]:
    """Load earnings call transcript PDFs as LangChain Documents with quarter metadata."""
    pdf_files = discover_files(transcripts_dir, (".pdf",))
    documents: list[Document] = []

    for pdf_path in pdf_files:
        try:
            text = load_pdf_text(pdf_path)
            quarter = detect_quarter_from_text(text)
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_path),
                        "filename": pdf_path.name,
                        "doc_type": "transcript",
                        "fiscal_quarter": quarter.label if quarter else "Unknown",
                    },
                )
            )
            logger.info(
                "Loaded transcript: %s (quarter=%s)",
                pdf_path.name,
                quarter.label if quarter else "Unknown",
            )
        except ValueError as exc:
            logger.error("Skipping invalid transcript %s: %s", pdf_path.name, exc)

    return documents


def load_report_documents(reports_dir: Path) -> list[Document]:
    """Load annual report PDFs as LangChain Documents."""
    pdf_files = discover_files(reports_dir, (".pdf",))
    documents: list[Document] = []

    for pdf_path in pdf_files:
        try:
            text = load_pdf_text(pdf_path)
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_path),
                        "filename": pdf_path.name,
                        "doc_type": "annual_report",
                    },
                )
            )
            logger.info("Loaded report: %s", pdf_path.name)
        except ValueError as exc:
            logger.error("Skipping invalid report %s: %s", pdf_path.name, exc)

    return documents
