from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    CLASSIFYING = "classifying"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class PDFDocument(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    file_path: str
    file_size: int
    status: ProcessingStatus = ProcessingStatus.PENDING
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    extracted_text: Optional[str] = None
    classification: Optional[str] = None
    classification_confidence: Optional[float] = None
    ai_summary: Optional[str] = None
    ai_keywords: list[str] = Field(default_factory=list)
    ai_entities: list[dict] = Field(default_factory=list)
    ai_sentiment: Optional[str] = None
    page_count: Optional[int] = None
    error: Optional[str] = None


class UploadResponse(BaseModel):
    id: str
    filename: str
    file_size: int
    status: ProcessingStatus
    message: str


class DocumentStatusResponse(BaseModel):
    id: str
    filename: str
    status: ProcessingStatus
    classification: Optional[str] = None
    classification_confidence: Optional[float] = None
    page_count: Optional[int] = None
    uploaded_at: datetime
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class ProcessingResult(BaseModel):
    id: str
    filename: str
    status: ProcessingStatus
    classification: Optional[str] = None
    classification_confidence: Optional[float] = None
    extracted_text: Optional[str] = None
    ai_summary: Optional[str] = None
    ai_keywords: list[str] = Field(default_factory=list)
    ai_entities: list[dict] = Field(default_factory=list)
    ai_sentiment: Optional[str] = None
    page_count: Optional[int] = None
    uploaded_at: datetime
    completed_at: Optional[datetime] = None


class ErrorResponse(BaseModel):
    detail: str
