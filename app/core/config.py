import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
ALLOWED_EXTENSIONS = {".pdf"}

# AI / Classification settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
AI_MODEL = os.getenv("AI_MODEL", "gpt-3.5-turbo")

# Classification categories
PDF_CATEGORIES = [
    "scientific_paper",
    "legal_document",
    "financial_report",
    "resume",
    "invoice",
    "manual_or_guide",
    "letter_or_correspondence",
    "book_or_chapter",
    "news_article",
    "government_document",
    "medical_record",
    "other",
]
