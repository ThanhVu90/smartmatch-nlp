from __future__ import annotations

import math
from collections import Counter

from .text_utils import term_frequency


class SimpleTfidfVectorizer:
    def __init__(self, max_ngram: int = 2) -> None:
        self.max_ngram = max_ngram
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "SimpleTfidfVectorizer":
        document_frequencies: Counter[str] = Counter()
        total_documents = max(len(texts), 1)

        for text in texts:
            features = set(term_frequency(text, max_ngram=self.max_ngram))
            document_frequencies.update(features)

        self.idf = {
            term: math.log((1 + total_documents) / (1 + frequency)) + 1.0
            for term, frequency in document_frequencies.items()
        }
        return self

    def transform_one(self, text: str) -> dict[str, float]:
        if not self.idf:
            raise ValueError("Vectorizer must be fitted before transform_one is called.")

        frequencies = term_frequency(text, max_ngram=self.max_ngram)
        total_terms = sum(frequencies.values()) or 1
        return {
            term: (count / total_terms) * self.idf[term]
            for term, count in frequencies.items()
            if term in self.idf
        }

    def top_keywords(
        self,
        text: str,
        top_k: int = 10,
        single_terms_only: bool = False,
    ) -> list[str]:
        weighted_terms = self.transform_one(text)
        if single_terms_only:
            weighted_terms = {
                term: weight
                for term, weight in weighted_terms.items()
                if " " not in term
            }
        ranked = sorted(
            weighted_terms.items(),
            key=lambda item: (item[1], len(item[0])),
            reverse=True,
        )
        return [term for term, _ in ranked[:top_k]]


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    overlap = set(left) & set(right)
    numerator = sum(left[term] * right[term] for term in overlap)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)
