"""AI-powered document processing: summarization, keyword extraction, entity recognition, sentiment."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field

from app.core.config import AI_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)


@dataclass
class AIProcessingResult:
    summary: str
    keywords: list[str]
    entities: list[dict]
    sentiment: str


# --- Fallback extractive methods (no external AI needed) ---

_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "can", "could", "of", "in", "to", "for",
    "with", "on", "at", "from", "by", "about", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "and",
    "but", "or", "nor", "not", "so", "yet", "both", "either", "neither",
    "each", "every", "all", "any", "few", "more", "most", "other", "some",
    "such", "no", "only", "own", "same", "than", "too", "very", "just",
    "because", "if", "when", "where", "how", "what", "which", "who",
    "whom", "this", "that", "these", "those", "it", "its", "i", "me",
    "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "also", "then", "there", "here", "up",
    "out", "over", "under", "again", "further", "once",
}


def _extractive_summary(text: str, num_sentences: int = 5) -> str:
    """Create a simple extractive summary by picking the most representative sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Score sentences by word frequency
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    word_freq = Counter(w for w in words if w not in _STOP_WORDS)

    scored = []
    for i, sent in enumerate(sentences):
        sent_words = re.findall(r'\b[a-z]{3,}\b', sent.lower())
        score = sum(word_freq.get(w, 0) for w in sent_words if w not in _STOP_WORDS)
        # Bias toward earlier sentences
        position_bonus = max(0, (len(sentences) - i)) / len(sentences)
        scored.append((i, score + position_bonus * 10, sent))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = sorted(scored[:num_sentences], key=lambda x: x[0])
    return " ".join(item[2] for item in top)


def _extract_keywords(text: str, top_n: int = 10) -> list[str]:
    """Extract keywords using term frequency."""
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    filtered = [w for w in words if w not in _STOP_WORDS]
    freq = Counter(filtered)
    return [word for word, _ in freq.most_common(top_n)]


def _extract_entities_simple(text: str) -> list[dict]:
    """Extract likely named entities using capitalization patterns."""
    # Match sequences of capitalized words (simple NER heuristic)
    pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
    matches = re.findall(pattern, text)
    # Filter out sentence starters by requiring at least 2 words or known patterns
    entity_freq: Counter = Counter()
    for match in matches:
        if len(match.split()) >= 2 or len(match) > 5:
            entity_freq[match] += 1

    entities = []
    for name, count in entity_freq.most_common(15):
        entities.append({"name": name, "count": count, "type": "unknown"})
    return entities


def _simple_sentiment(text: str) -> str:
    """Very basic sentiment heuristic."""
    positive_words = {
        "good", "great", "excellent", "positive", "success", "benefit",
        "improve", "growth", "profit", "gain", "advantage", "strong",
        "innovative", "effective", "efficient", "achievement",
    }
    negative_words = {
        "bad", "poor", "negative", "loss", "fail", "risk", "decline",
        "problem", "issue", "concern", "weak", "threat", "damage",
        "decrease", "deficit", "liability", "error",
    }
    words = set(re.findall(r'\b[a-z]+\b', text.lower()))
    pos = len(words & positive_words)
    neg = len(words & negative_words)

    if pos > neg + 2:
        return "positive"
    elif neg > pos + 2:
        return "negative"
    return "neutral"


# --- AI-powered methods ---

def _process_with_ai(text: str) -> AIProcessingResult:
    """Process document using OpenAI API for summarization, keywords, entities, and sentiment."""
    try:
        from openai import OpenAI
    except ImportError:
        logger.warning("openai package not installed, using fallback processing")
        return _process_fallback(text)

    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set, using fallback processing")
        return _process_fallback(text)

    client = OpenAI(api_key=OPENAI_API_KEY)
    # Use first 4000 chars to stay within token limits
    sample = text[:4000]

    prompt = f"""Analyze the following document text and provide:

1. A concise summary (3-5 sentences)
2. Top 10 keywords
3. Named entities (people, organizations, locations) with their types
4. Overall sentiment (positive, negative, or neutral)

Respond with a JSON object:
{{
  "summary": "...",
  "keywords": ["word1", "word2", ...],
  "entities": [{{"name": "...", "type": "person|organization|location|date|other"}}],
  "sentiment": "positive|negative|neutral"
}}

Document text:
---
{sample}
---

Respond ONLY with valid JSON."""

    try:
        response = client.chat.completions.create(
            model=AI_MODEL,
            messages=[
                {"role": "system", "content": "You are a document analysis expert. Always respond with valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
        )
        content = response.choices[0].message.content or ""
        content = re.sub(r"^```(?:json)?\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content.strip())
        result = json.loads(content)
        return AIProcessingResult(
            summary=result.get("summary", ""),
            keywords=result.get("keywords", []),
            entities=result.get("entities", []),
            sentiment=result.get("sentiment", "neutral"),
        )
    except Exception as exc:
        logger.error("AI processing failed: %s — using fallback", exc)
        return _process_fallback(text)


def _process_fallback(text: str) -> AIProcessingResult:
    """Process document using local heuristics (no AI API required)."""
    return AIProcessingResult(
        summary=_extractive_summary(text),
        keywords=_extract_keywords(text),
        entities=_extract_entities_simple(text),
        sentiment=_simple_sentiment(text),
    )


def process_document(text: str, use_ai: bool = True) -> AIProcessingResult:
    """Run AI processing pipeline on extracted document text.

    Attempts AI-powered analysis first, falling back to heuristic-based
    processing if the API is unavailable.

    Args:
        text: The extracted text content.
        use_ai: Whether to attempt AI-powered processing.

    Returns:
        AIProcessingResult with summary, keywords, entities, and sentiment.
    """
    if not text or not text.strip():
        return AIProcessingResult(
            summary="No text content available for analysis.",
            keywords=[],
            entities=[],
            sentiment="neutral",
        )

    if use_ai and OPENAI_API_KEY:
        return _process_with_ai(text)

    return _process_fallback(text)
