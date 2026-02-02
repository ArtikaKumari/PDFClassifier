"""In-memory document store for tracking PDF processing state."""

from __future__ import annotations

import threading
from typing import Optional

from app.models.schemas import PDFDocument


class DocumentStore:
    """Thread-safe in-memory store for PDF documents."""

    def __init__(self) -> None:
        self._documents: dict[str, PDFDocument] = {}
        self._lock = threading.Lock()

    def add(self, doc: PDFDocument) -> None:
        with self._lock:
            self._documents[doc.id] = doc

    def get(self, doc_id: str) -> Optional[PDFDocument]:
        with self._lock:
            return self._documents.get(doc_id)

    def update(self, doc_id: str, **kwargs) -> Optional[PDFDocument]:
        with self._lock:
            doc = self._documents.get(doc_id)
            if doc is None:
                return None
            updated = doc.model_copy(update=kwargs)
            self._documents[doc_id] = updated
            return updated

    def list_all(self) -> list[PDFDocument]:
        with self._lock:
            return list(self._documents.values())

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            return self._documents.pop(doc_id, None) is not None


store = DocumentStore()
