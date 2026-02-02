"""Extract text content from PDF files using PyMuPDF (fitz)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    text: str
    page_count: int
    pages: list[str]


def extract_text_from_pdf(file_path: str | Path) -> ExtractionResult:
    """Extract text from all pages of a PDF file.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ExtractionResult with full text, page count, and per-page text.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the file cannot be opened as a PDF.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ValueError(f"Failed to open PDF: {exc}") from exc

    pages: list[str] = []
    try:
        for page in doc:
            page_text = page.get_text("text")
            pages.append(page_text)
    finally:
        doc.close()

    full_text = "\n\n".join(pages)
    logger.info("Extracted %d characters from %d pages of %s", len(full_text), len(pages), path.name)

    return ExtractionResult(text=full_text, page_count=len(pages), pages=pages)
