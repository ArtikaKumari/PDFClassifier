"""Tests for the PDF Classifier application."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from unittest.mock import patch

import fitz  # PyMuPDF
import pytest
from fastapi.testclient import TestClient

from app.core.config import RESULTS_DIR, UPLOAD_DIR
from app.core.store import DocumentStore, store
from app.models.schemas import PDFDocument, ProcessingStatus
from app.services.ai_processor import (
    AIProcessingResult,
    _extract_keywords,
    _extractive_summary,
    _simple_sentiment,
    process_document,
)
from app.services.classifier import (
    ClassificationResult,
    _classify_with_keywords,
    classify_document,
)
from app.services.text_extraction import ExtractionResult, extract_text_from_pdf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pdf(text: str = "Hello, this is a test PDF document.") -> bytes:
    """Create a minimal valid PDF with the given text in memory."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_upload_file(content: bytes, filename: str = "test.pdf"):
    """Create a file-like object suitable for TestClient upload."""
    return ("file", (filename, io.BytesIO(content), "application/pdf"))


# ---------------------------------------------------------------------------
# Unit Tests — Text Extraction
# ---------------------------------------------------------------------------

class TestTextExtraction:
    def test_extract_from_valid_pdf(self, tmp_path):
        pdf_bytes = _make_pdf("Sample extraction text for testing.")
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(pdf_bytes)

        result = extract_text_from_pdf(str(pdf_path))

        assert isinstance(result, ExtractionResult)
        assert result.page_count == 1
        assert "Sample extraction text" in result.text
        assert len(result.pages) == 1

    def test_extract_from_multipage_pdf(self, tmp_path):
        doc = fitz.open()
        for i in range(3):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {i + 1} content.")
        pdf_path = tmp_path / "multi.pdf"
        doc.save(str(pdf_path))
        doc.close()

        result = extract_text_from_pdf(str(pdf_path))

        assert result.page_count == 3
        assert len(result.pages) == 3
        assert "Page 1" in result.pages[0]
        assert "Page 3" in result.pages[2]

    def test_extract_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/path/file.pdf")

    def test_extract_invalid_pdf(self, tmp_path):
        bad_file = tmp_path / "bad.pdf"
        bad_file.write_text("this is not a pdf")

        with pytest.raises(ValueError, match="Failed to open PDF"):
            extract_text_from_pdf(str(bad_file))


# ---------------------------------------------------------------------------
# Unit Tests — Classifier
# ---------------------------------------------------------------------------

class TestClassifier:
    def test_keyword_classification_scientific(self):
        text = (
            "Abstract: This paper presents a hypothesis and methodology "
            "for an experiment. The conclusion references prior work et al."
        )
        result = _classify_with_keywords(text)
        assert result.category == "scientific_paper"
        assert result.confidence > 0

    def test_keyword_classification_invoice(self):
        text = "Invoice #1234. Bill to: ACME Corp. Subtotal: $500. Tax: $50. Total: $550. Due date: 2024-01-15."
        result = _classify_with_keywords(text)
        assert result.category == "invoice"

    def test_keyword_classification_legal(self):
        text = "Whereas the plaintiff and defendant hereby agree pursuant to the jurisdiction of this court."
        result = _classify_with_keywords(text)
        assert result.category == "legal_document"

    def test_empty_text_returns_other(self):
        result = classify_document("")
        assert result.category == "other"
        assert result.confidence == 0.0

    def test_no_match_returns_other(self):
        result = _classify_with_keywords("xyzzy foo bar baz")
        assert result.category == "other"

    def test_classify_without_ai(self):
        text = "Revenue increased. Net income grew. Fiscal year balance sheet shows profit and assets."
        result = classify_document(text, use_ai=False)
        assert result.category == "financial_report"


# ---------------------------------------------------------------------------
# Unit Tests — AI Processor
# ---------------------------------------------------------------------------

class TestAIProcessor:
    def test_extractive_summary(self):
        text = (
            "Machine learning is a subset of artificial intelligence. "
            "It allows computers to learn from data. "
            "Deep learning uses neural networks with many layers. "
            "Natural language processing handles text data. "
            "Computer vision processes image data. "
            "These fields are rapidly advancing. "
            "Many applications exist in healthcare. "
            "Finance also benefits from these techniques."
        )
        summary = _extractive_summary(text, num_sentences=3)
        assert len(summary) > 0
        # Should be shorter than the original
        assert len(summary) < len(text)

    def test_extract_keywords(self):
        text = "Python programming language. Python is used for machine learning. Python data science."
        keywords = _extract_keywords(text, top_n=5)
        assert "python" in keywords

    def test_simple_sentiment_positive(self):
        text = "Great success with excellent growth and strong innovative achievement."
        assert _simple_sentiment(text) == "positive"

    def test_simple_sentiment_negative(self):
        text = "Poor performance with loss and risk. Decline and damage are a concern."
        assert _simple_sentiment(text) == "negative"

    def test_simple_sentiment_neutral(self):
        text = "The report contains data about the quarterly review period."
        assert _simple_sentiment(text) == "neutral"

    def test_process_empty_text(self):
        result = process_document("")
        assert result.summary == "No text content available for analysis."
        assert result.keywords == []
        assert result.sentiment == "neutral"

    def test_process_without_ai(self):
        text = "Python is a popular programming language used for data science and machine learning applications."
        result = process_document(text, use_ai=False)
        assert isinstance(result, AIProcessingResult)
        assert len(result.summary) > 0
        assert len(result.keywords) > 0
        assert result.sentiment in ("positive", "negative", "neutral")


# ---------------------------------------------------------------------------
# Unit Tests — Document Store
# ---------------------------------------------------------------------------

class TestDocumentStore:
    def test_add_and_get(self):
        s = DocumentStore()
        doc = PDFDocument(filename="test.pdf", file_path="/tmp/test.pdf", file_size=100)
        s.add(doc)
        retrieved = s.get(doc.id)
        assert retrieved is not None
        assert retrieved.filename == "test.pdf"

    def test_get_nonexistent(self):
        s = DocumentStore()
        assert s.get("nonexistent") is None

    def test_update(self):
        s = DocumentStore()
        doc = PDFDocument(filename="test.pdf", file_path="/tmp/test.pdf", file_size=100)
        s.add(doc)
        updated = s.update(doc.id, status=ProcessingStatus.COMPLETED)
        assert updated is not None
        assert updated.status == ProcessingStatus.COMPLETED

    def test_update_nonexistent(self):
        s = DocumentStore()
        assert s.update("nonexistent", status=ProcessingStatus.COMPLETED) is None

    def test_list_all(self):
        s = DocumentStore()
        doc1 = PDFDocument(filename="a.pdf", file_path="/tmp/a.pdf", file_size=100)
        doc2 = PDFDocument(filename="b.pdf", file_path="/tmp/b.pdf", file_size=200)
        s.add(doc1)
        s.add(doc2)
        all_docs = s.list_all()
        assert len(all_docs) == 2

    def test_delete(self):
        s = DocumentStore()
        doc = PDFDocument(filename="test.pdf", file_path="/tmp/test.pdf", file_size=100)
        s.add(doc)
        assert s.delete(doc.id) is True
        assert s.get(doc.id) is None
        assert s.delete(doc.id) is False


# ---------------------------------------------------------------------------
# Integration Tests — API Endpoints
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clear_store():
    """Clear the global store before each test."""
    store._documents.clear()
    yield
    store._documents.clear()


@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


class TestAPI:
    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "PDF Classifier API" in resp.text

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    def test_upload_pdf(self, client):
        pdf_bytes = _make_pdf("Test document for upload endpoint.")
        resp = client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        assert resp.status_code == 202
        data = resp.json()
        assert data["filename"] == "test.pdf"
        assert data["status"] == "pending"
        assert "id" in data

    def test_upload_non_pdf_rejected(self, client):
        files = [("file", ("test.txt", io.BytesIO(b"hello"), "text/plain"))]
        resp = client.post("/api/v1/upload", files=files)
        assert resp.status_code == 400
        assert "Invalid file type" in resp.json()["detail"]

    def test_upload_empty_file_rejected(self, client):
        files = [("file", ("empty.pdf", io.BytesIO(b""), "application/pdf"))]
        resp = client.post("/api/v1/upload", files=files)
        assert resp.status_code == 400

    def test_list_documents_empty(self, client):
        resp = client.get("/api/v1/documents")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_documents_after_upload(self, client):
        pdf_bytes = _make_pdf("List test.")
        client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        time.sleep(0.5)  # Give background task time to start

        resp = client.get("/api/v1/documents")
        assert resp.status_code == 200
        docs = resp.json()
        assert len(docs) == 1

    def test_get_document_status(self, client):
        pdf_bytes = _make_pdf("Status check.")
        upload_resp = client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        doc_id = upload_resp.json()["id"]

        resp = client.get(f"/api/v1/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == doc_id

    def test_get_document_not_found(self, client):
        resp = client.get("/api/v1/documents/nonexistent-id")
        assert resp.status_code == 404

    def test_full_pipeline(self, client):
        """Test complete upload -> wait -> results flow."""
        pdf_bytes = _make_pdf(
            "Abstract: This scientific paper presents a hypothesis and methodology. "
            "The experiment was conducted following peer-reviewed standards. "
            "References and conclusions are provided et al."
        )
        upload_resp = client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        assert upload_resp.status_code == 202
        doc_id = upload_resp.json()["id"]

        # Wait for background processing to complete
        for _ in range(20):
            status_resp = client.get(f"/api/v1/documents/{doc_id}")
            if status_resp.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.3)

        status = status_resp.json()
        assert status["status"] == "completed", f"Pipeline did not complete: {status}"
        assert status["classification"] is not None

        # Get full results
        results_resp = client.get(f"/api/v1/documents/{doc_id}/results")
        assert results_resp.status_code == 200
        results = results_resp.json()
        assert results["extracted_text"] is not None
        assert results["ai_summary"] is not None
        assert results["ai_keywords"] is not None

    def test_download_results(self, client):
        """Test that completed documents can be downloaded as JSON."""
        pdf_bytes = _make_pdf("Revenue increased this fiscal year. Net income and profit grew.")
        upload_resp = client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        doc_id = upload_resp.json()["id"]

        # Wait for processing
        for _ in range(20):
            status_resp = client.get(f"/api/v1/documents/{doc_id}")
            if status_resp.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.3)

        assert status_resp.json()["status"] == "completed"

        # Download
        dl_resp = client.get(f"/api/v1/documents/{doc_id}/download")
        assert dl_resp.status_code == 200
        assert dl_resp.headers["content-type"] == "application/json"
        result_data = dl_resp.json()
        assert result_data["id"] == doc_id
        assert "classification" in result_data

    def test_download_pending_document_rejected(self, client):
        # Manually add a pending document
        doc = PDFDocument(filename="pending.pdf", file_path="/tmp/p.pdf", file_size=100)
        store.add(doc)

        resp = client.get(f"/api/v1/documents/{doc.id}/download")
        assert resp.status_code == 409

    def test_results_pending_document_rejected(self, client):
        doc = PDFDocument(filename="pending.pdf", file_path="/tmp/p.pdf", file_size=100)
        store.add(doc)

        resp = client.get(f"/api/v1/documents/{doc.id}/results")
        assert resp.status_code == 409

    def test_delete_document(self, client):
        pdf_bytes = _make_pdf("Delete me.")
        upload_resp = client.post("/api/v1/upload", files=[_make_upload_file(pdf_bytes)])
        doc_id = upload_resp.json()["id"]

        del_resp = client.delete(f"/api/v1/documents/{doc_id}")
        assert del_resp.status_code == 204

        # Verify it's gone
        get_resp = client.get(f"/api/v1/documents/{doc_id}")
        assert get_resp.status_code == 404

    def test_delete_not_found(self, client):
        resp = client.delete("/api/v1/documents/nonexistent-id")
        assert resp.status_code == 404
