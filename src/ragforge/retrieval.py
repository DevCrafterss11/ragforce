"""Dependency-free BM25, deterministic embeddings, fusion, and reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


def tokenize(text: str) -> list[str]:
    """Mix Latin words/numbers with Chinese character bigrams for a robust local fallback."""

    lowered = text.lower()
    words = re.findall(r"[a-z0-9_]{2,}|[\u3400-\u9fff]", lowered)
    chinese = "".join(token for token in words if len(token) == 1 and "\u3400" <= token <= "\u9fff")
    bigrams = [chinese[index : index + 2] for index in range(max(0, len(chinese) - 1))]
    return words + bigrams


class HashEmbedding:
    """Stable local fallback; replace with BGEEmbedding in production."""

    def __init__(self, dimension: int = 192) -> None:
        self.dimension = dimension

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    @staticmethod
    def cosine(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right))


class BM25:
    def __init__(self, texts: Iterable[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(text) for text in texts]
        self.doc_lengths = [len(document) for document in self.documents]
        self.avg_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.frequencies = [Counter(document) for document in self.documents]
        self.document_frequency: Counter[str] = Counter()
        for document in self.documents:
            self.document_frequency.update(set(document))

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        total = len(self.documents)
        scores: list[float] = []
        for index, frequencies in enumerate(self.frequencies):
            score = 0.0
            length = self.doc_lengths[index]
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                score += idf * frequency * (self.k1 + 1) / denominator
            scores.append(score)
        return scores


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def rrf(rankings: list[list[int]], *, k: int = 60) -> dict[int, float]:
    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] += 1.0 / (k + rank)
    return dict(scores)


@dataclass(frozen=True)
class RerankResult:
    index: int
    score: float


class LexicalReranker:
    """Safe fallback interface for a future Cross-Encoder reranker."""

    def score(self, query: str, text: str) -> float:
        query_terms = set(tokenize(query))
        document_terms = set(tokenize(text))
        if not query_terms:
            return 0.0
        exact = len(query_terms & document_terms) / len(query_terms)
        phrase_bonus = 0.15 if query.lower() in text.lower() else 0.0
        return min(1.0, exact + phrase_bonus)
