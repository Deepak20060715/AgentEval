"""Shared text normalization, tokenization, and formatting helpers."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from typing import Iterable

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "will", "with", "would", "can", "could", "should", "may", "might",
    "do", "does", "did", "been", "being", "not", "no", "yes", "if", "then", "than",
    "there", "their", "they", "them", "we", "you", "your", "i", "me", "my", "our",
    "about", "into", "over", "after", "before", "between", "such", "also", "more",
}


def normalize_text(text: str | None) -> str:
    """Normalize whitespace, unicode, and punctuation spacing while keeping words intact."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text)).strip().lower()
    cleaned = re.sub(r"[^\w\s.%/-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def tokenize_words(text: str | None, remove_stopwords: bool = False) -> list[str]:
    """Extract lowercase word and numeric tokens."""
    if not text:
        return []
    tokens = re.findall(r"[a-zA-Z0-9]+(?:[./-][a-zA-Z0-9]+)*", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def split_sentences(text: str | None) -> list[str]:
    """Split text into non-empty sentences cleanly."""
    if not text or not text.strip():
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [part.strip() for part in parts if part and part.strip()]


def extract_numbers(text: str | None) -> list[str]:
    """Extract normalized numbers, percentages, and years from text."""
    if not text:
        return []
    raw_numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", text)
    return [num.replace(",", "") for num in raw_numbers]


def extract_capitalized_entities(text: str | None) -> list[str]:
    """Extract capitalized multi-word or proper-like terms conservatively."""
    if not text:
        return []
    candidates = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,})*\b", text)
    seen: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.append(item)
    return seen


def cosine_token_similarity(text_a: str | None, text_b: str | None) -> float:
    """Compute token-frequency cosine similarity in range [0.0, 1.0]."""
    tokens_a = tokenize_words(text_a, remove_stopwords=True) or tokenize_words(text_a)
    tokens_b = tokenize_words(text_b, remove_stopwords=True) or tokenize_words(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    vec_a = Counter(tokens_a)
    vec_b = Counter(tokens_b)
    intersection = set(vec_a.keys()) & set(vec_b.keys())
    numerator = sum(vec_a[w] * vec_b[w] for w in intersection)
    denom_a = math.sqrt(sum(v * v for v in vec_a.values()))
    denom_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if denom_a == 0.0 or denom_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / (denom_a * denom_b)))


def jaccard_similarity(items_a: Iterable[str], items_b: Iterable[str]) -> float:
    """Compute Jaccard overlap between two token collections in [0.0, 1.0]."""
    set_a = set(items_a)
    set_b = set(items_b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def make_test_case_key(question: str, provided_key: str | None = None) -> str:
    """Create a deterministic normalized key for matching comparable test cases."""
    if provided_key and provided_key.strip():
        return provided_key.strip()
    norm = normalize_text(question)
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]
    return f"case_{digest}"


def sanitize_pdf_text(text: str | None) -> str:
    """Replace characters unsupported by built-in PDF Latin-1 fonts safely."""
    if not text:
        return ""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00a0": " ",
    }
    cleaned = str(text)
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")
