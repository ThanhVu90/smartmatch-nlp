from __future__ import annotations

import re
import unicodedata
from collections import Counter

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "building",
    "built",
    "by",
    "can",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "this",
    "to",
    "using",
    "with",
    "we",
    "will",
    "you",
    "your",
    "years",
    "year",
    "role",
    "experience",
    "experienced",
    "engineer",
    "candidate",
    "candidates",
    "team",
    "teams",
    "work",
    "worked",
    "working",
    "skills",
    "systems",
    "services",
    "product",
    "products",
    "internal",
    "support",
    "automation",
    "preferred",
    "plus",
    "also",
    "closely",
    "ready",
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_text(text: str) -> str:
    text = strip_accents(text.lower())
    text = re.sub(r"[^a-z0-9+#./-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    return [token for token in normalized.split() if token and token not in STOPWORDS]


def generate_ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[index : index + n]) for index in range(0, max(len(tokens) - n + 1, 0))]


def term_frequency(text: str, max_ngram: int = 2) -> Counter[str]:
    tokens = tokenize(text)
    counts: Counter[str] = Counter(tokens)
    for ngram_size in range(2, max_ngram + 1):
        counts.update(generate_ngrams(tokens, ngram_size))
    return counts

