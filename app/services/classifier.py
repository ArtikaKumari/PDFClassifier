"""Classify PDF documents based on their extracted text content."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from app.core.config import AI_MODEL, OPENAI_API_KEY, PDF_CATEGORIES

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    category: str
    confidence: float
    reasoning: str


# Keyword-based heuristic patterns for fallback classification
_KEYWORD_PATTERNS: dict[str, list[str]] = {
    "scientific_paper": [
        "abstract", "introduction", "methodology", "conclusion",
        "references", "hypothesis", "experiment", "doi",
        "peer-reviewed", "journal", "et al",
    ],
    "legal_document": [
        "whereas", "hereby", "plaintiff", "defendant",
        "jurisdiction", "statute", "pursuant", "herein",
        "court", "legal", "attorney", "counsel",
    ],
    "financial_report": [
        "revenue", "net income", "balance sheet", "fiscal year",
        "earnings", "shareholders", "quarterly", "profit",
        "assets", "liabilities", "cash flow", "dividend",
    ],
    "resume": [
        "experience", "education", "skills", "objective",
        "employment", "certifications", "references available",
        "proficient", "curriculum vitae", "career",
    ],
    "invoice": [
        "invoice", "bill to", "due date", "payment",
        "subtotal", "total", "tax", "amount due",
        "purchase order", "qty", "unit price",
    ],
    "manual_or_guide": [
        "instructions", "step-by-step", "chapter",
        "table of contents", "getting started", "troubleshooting",
        "appendix", "how to", "user guide", "manual",
    ],
    "letter_or_correspondence": [
        "dear", "sincerely", "regards", "yours truly",
        "to whom it may concern", "enclosed", "attached",
    ],
    "book_or_chapter": [
        "chapter", "preface", "foreword", "epilogue",
        "table of contents", "isbn", "published by",
    ],
    "news_article": [
        "reported", "according to", "press release",
        "breaking news", "sources say", "journalist",
        "correspondent", "headline",
    ],
    "government_document": [
        "federal", "regulation", "amendment", "senate",
        "congress", "executive order", "public law",
        "department of", "government", "municipal",
    ],
    "medical_record": [
        "patient", "diagnosis", "treatment", "prescription",
        "medical history", "symptoms", "physician",
        "clinical", "dosage", "prognosis",
    ],
}


def _classify_with_keywords(text: str) -> ClassificationResult:
    """Fallback keyword-based classification when AI is unavailable."""
    text_lower = text.lower()
    scores: dict[str, int] = {}

    for category, keywords in _KEYWORD_PATTERNS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[category] = score

    if not scores or max(scores.values()) == 0:
        return ClassificationResult(
            category="other",
            confidence=0.1,
            reasoning="No strong keyword matches found.",
        )

    best_category = max(scores, key=scores.get)  # type: ignore[arg-type]
    best_score = scores[best_category]
    total_keywords = len(_KEYWORD_PATTERNS[best_category])
    confidence = min(round(best_score / total_keywords, 2), 1.0)

    return ClassificationResult(
        category=best_category,
        confidence=confidence,
        reasoning=f"Keyword match: {best_score}/{total_keywords} keywords matched for '{best_category}'.",
    )


def _classify_with_ai(text: str) -> ClassificationResult:
    """Classify document using OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError:
        logger.warning("openai package not installed, falling back to keyword classification")
        return _classify_with_keywords(text)

    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set, falling back to keyword classification")
        return _classify_with_keywords(text)

    client = OpenAI(api_key=OPENAI_API_KEY)

    # Use first 3000 chars to stay within token limits
    sample = text[:3000]
    categories_str = ", ".join(PDF_CATEGORIES)

    prompt = f"""Classify the following document text into exactly one of these categories:
{categories_str}

Respond with a JSON object containing:
- "category": one of the categories listed above
- "confidence": a float between 0.0 and 1.0
- "reasoning": a brief explanation for the classification

Document text:
---
{sample}
---

Respond ONLY with valid JSON."""

    try:
        response = client.chat.completions.create(
            model=AI_MODEL,
            messages=[
                {"role": "system", "content": "You are a document classification expert. Always respond with valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=300,
        )
        content = response.choices[0].message.content or ""
        # Strip markdown code fences if present
        content = re.sub(r"^```(?:json)?\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content.strip())
        result = json.loads(content)
        category = result.get("category", "other")
        if category not in PDF_CATEGORIES:
            category = "other"
        return ClassificationResult(
            category=category,
            confidence=float(result.get("confidence", 0.5)),
            reasoning=result.get("reasoning", "AI classification"),
        )
    except Exception as exc:
        logger.error("AI classification failed: %s — falling back to keywords", exc)
        return _classify_with_keywords(text)


def classify_document(text: str, use_ai: bool = True) -> ClassificationResult:
    """Classify a document based on its text content.

    Uses AI-based classification when available, otherwise falls back to
    keyword-based heuristics.

    Args:
        text: The extracted text content of the document.
        use_ai: Whether to attempt AI classification first.

    Returns:
        ClassificationResult with category, confidence, and reasoning.
    """
    if not text or not text.strip():
        return ClassificationResult(
            category="other",
            confidence=0.0,
            reasoning="No text content to classify.",
        )

    if use_ai and OPENAI_API_KEY:
        return _classify_with_ai(text)

    return _classify_with_keywords(text)
