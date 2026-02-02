"""End-to-end PDF processing pipeline: extract -> classify -> AI process."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.core.store import store
from app.models.schemas import ProcessingStatus
from app.services.ai_processor import process_document
from app.services.classifier import classify_document
from app.services.text_extraction import extract_text_from_pdf

logger = logging.getLogger(__name__)


def run_pipeline(doc_id: str) -> None:
    """Run the full processing pipeline for a document.

    Steps:
        1. Text extraction from PDF
        2. Classification based on content
        3. AI processing (summarization, keywords, entities, sentiment)

    Updates the document store at each stage.
    """
    doc = store.get(doc_id)
    if doc is None:
        logger.error("Document %s not found in store", doc_id)
        return

    # --- Step 1: Text Extraction ---
    store.update(doc_id, status=ProcessingStatus.EXTRACTING)
    try:
        extraction = extract_text_from_pdf(doc.file_path)
        store.update(
            doc_id,
            extracted_text=extraction.text,
            page_count=extraction.page_count,
        )
        logger.info("Extraction complete for %s: %d pages", doc_id, extraction.page_count)
    except Exception as exc:
        logger.error("Extraction failed for %s: %s", doc_id, exc)
        store.update(
            doc_id,
            status=ProcessingStatus.FAILED,
            error=f"Text extraction failed: {exc}",
        )
        return

    # --- Step 2: Classification ---
    store.update(doc_id, status=ProcessingStatus.CLASSIFYING)
    try:
        classification = classify_document(extraction.text)
        store.update(
            doc_id,
            classification=classification.category,
            classification_confidence=classification.confidence,
        )
        logger.info(
            "Classification complete for %s: %s (%.2f)",
            doc_id, classification.category, classification.confidence,
        )
    except Exception as exc:
        logger.error("Classification failed for %s: %s", doc_id, exc)
        store.update(
            doc_id,
            status=ProcessingStatus.FAILED,
            error=f"Classification failed: {exc}",
        )
        return

    # --- Step 3: AI Processing ---
    store.update(doc_id, status=ProcessingStatus.PROCESSING)
    try:
        ai_result = process_document(extraction.text)
        store.update(
            doc_id,
            ai_summary=ai_result.summary,
            ai_keywords=ai_result.keywords,
            ai_entities=ai_result.entities,
            ai_sentiment=ai_result.sentiment,
            status=ProcessingStatus.COMPLETED,
            completed_at=datetime.now(timezone.utc),
        )
        logger.info("AI processing complete for %s", doc_id)
    except Exception as exc:
        logger.error("AI processing failed for %s: %s", doc_id, exc)
        store.update(
            doc_id,
            status=ProcessingStatus.FAILED,
            error=f"AI processing failed: {exc}",
        )
