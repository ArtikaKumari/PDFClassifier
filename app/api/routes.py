"""FastAPI routes for PDF upload, status, results, and download."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile

from app.core.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB, RESULTS_DIR, UPLOAD_DIR
from app.core.store import store
from app.models.schemas import (
    DocumentStatusResponse,
    PDFDocument,
    ProcessingResult,
    ProcessingStatus,
    UploadResponse,
)
from app.services.pipeline import run_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()

executor = ThreadPoolExecutor(max_workers=4)


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_pdf(file: UploadFile, background_tasks: BackgroundTasks):
    """Upload a PDF file for processing.

    The file is saved to disk and a background pipeline is started that:
    1. Extracts text from the PDF
    2. Classifies the document
    3. Runs AI analysis (summarization, keywords, entities, sentiment)
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{suffix}'. Only PDF files are accepted.",
        )

    # Validate content type
    if file.content_type and file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type '{file.content_type}'. Expected 'application/pdf'.",
        )

    # Read file and check size
    content = await file.read()
    file_size = len(content)
    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({file_size / 1024 / 1024:.1f} MB). Maximum size is {MAX_FILE_SIZE_MB} MB.",
        )

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Create document record
    doc = PDFDocument(filename=file.filename, file_path="", file_size=file_size)

    # Save file to disk
    dest = UPLOAD_DIR / f"{doc.id}{suffix}"
    dest.write_bytes(content)
    doc = doc.model_copy(update={"file_path": str(dest)})

    store.add(doc)
    logger.info("Uploaded %s (%d bytes) as %s", file.filename, file_size, doc.id)

    # Run processing pipeline in background
    background_tasks.add_task(run_pipeline, doc.id)

    return UploadResponse(
        id=doc.id,
        filename=doc.filename,
        file_size=doc.file_size,
        status=doc.status,
        message="PDF uploaded successfully. Processing has started.",
    )


@router.get("/documents", response_model=list[DocumentStatusResponse])
async def list_documents():
    """List all uploaded documents and their processing status."""
    docs = store.list_all()
    return [
        DocumentStatusResponse(
            id=d.id,
            filename=d.filename,
            status=d.status,
            classification=d.classification,
            classification_confidence=d.classification_confidence,
            page_count=d.page_count,
            uploaded_at=d.uploaded_at,
            completed_at=d.completed_at,
            error=d.error,
        )
        for d in docs
    ]


@router.get("/documents/{doc_id}", response_model=DocumentStatusResponse)
async def get_document_status(doc_id: str):
    """Get the processing status of a specific document."""
    doc = store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return DocumentStatusResponse(
        id=doc.id,
        filename=doc.filename,
        status=doc.status,
        classification=doc.classification,
        classification_confidence=doc.classification_confidence,
        page_count=doc.page_count,
        uploaded_at=doc.uploaded_at,
        completed_at=doc.completed_at,
        error=doc.error,
    )


@router.get("/documents/{doc_id}/results", response_model=ProcessingResult)
async def get_processing_results(doc_id: str):
    """Get full processing results for a completed document."""
    doc = store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    if doc.status == ProcessingStatus.FAILED:
        raise HTTPException(status_code=422, detail=f"Processing failed: {doc.error}")

    if doc.status != ProcessingStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"Document is still being processed. Current status: {doc.status.value}",
        )

    return ProcessingResult(
        id=doc.id,
        filename=doc.filename,
        status=doc.status,
        classification=doc.classification,
        classification_confidence=doc.classification_confidence,
        extracted_text=doc.extracted_text,
        ai_summary=doc.ai_summary,
        ai_keywords=doc.ai_keywords,
        ai_entities=doc.ai_entities,
        ai_sentiment=doc.ai_sentiment,
        page_count=doc.page_count,
        uploaded_at=doc.uploaded_at,
        completed_at=doc.completed_at,
    )


@router.get("/documents/{doc_id}/download")
async def download_results(doc_id: str):
    """Download processing results as a JSON file."""
    doc = store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    if doc.status == ProcessingStatus.FAILED:
        raise HTTPException(status_code=422, detail=f"Processing failed: {doc.error}")

    if doc.status != ProcessingStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"Document is still being processed. Current status: {doc.status.value}",
        )

    # Build results dict
    result_data = {
        "id": doc.id,
        "filename": doc.filename,
        "page_count": doc.page_count,
        "classification": doc.classification,
        "classification_confidence": doc.classification_confidence,
        "ai_summary": doc.ai_summary,
        "ai_keywords": doc.ai_keywords,
        "ai_entities": doc.ai_entities,
        "ai_sentiment": doc.ai_sentiment,
        "uploaded_at": doc.uploaded_at.isoformat(),
        "completed_at": doc.completed_at.isoformat() if doc.completed_at else None,
    }

    # Save to results directory
    result_file = RESULTS_DIR / f"{doc_id}_results.json"
    result_file.write_text(json.dumps(result_data, indent=2, ensure_ascii=False))

    from fastapi.responses import FileResponse

    return FileResponse(
        path=str(result_file),
        filename=f"{Path(doc.filename).stem}_results.json",
        media_type="application/json",
    )


@router.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str):
    """Delete a document and its associated files."""
    doc = store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    # Remove uploaded file
    upload_path = Path(doc.file_path)
    if upload_path.exists():
        upload_path.unlink()

    # Remove result file if it exists
    result_path = RESULTS_DIR / f"{doc_id}_results.json"
    if result_path.exists():
        result_path.unlink()

    store.delete(doc_id)
    logger.info("Deleted document %s", doc_id)
