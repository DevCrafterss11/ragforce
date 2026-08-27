"""Local vector index adapters for dense retrieval experiments."""

from __future__ import annotations

import os
from typing import Protocol


class VectorIndex(Protocol):
    name: str

    def search(self, query_vector: list[float], *, top_k: int) -> tuple[list[float], list[int]]: ...


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right)) if len(left) == len(right) else -1.0


class BruteForceVectorIndex:
    name = "brute_force"

    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors

    def search(self, query_vector: list[float], *, top_k: int) -> tuple[list[float], list[int]]:
        scores = [_cosine(query_vector, vector) for vector in self.vectors]
        ranking = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]
        return scores, ranking


class HnswVectorIndex:
    """Optional in-memory HNSW index backed by hnswlib.

    The index is rebuilt with the active in-process corpus cache. This is not a
    distributed production vector database; it is a local ANN path for measuring
    recall/latency trade-offs against the brute-force baseline.
    """

    def __init__(self, vectors: list[list[float]]) -> None:
        if not vectors:
            raise ValueError("HNSW index requires at least one vector")
        try:
            import hnswlib  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("HNSW 向量索引需要 hnswlib；安装：pip install -e '.[ann]'") from exc
        self.vectors = vectors
        self.name = "hnsw"
        dimension = len(vectors[0])
        self.index = hnswlib.Index(space="cosine", dim=dimension)
        self.index.init_index(
            max_elements=len(vectors),
            ef_construction=int(os.environ.get("RAGFORGE_HNSW_EF_CONSTRUCTION", "200")),
            M=int(os.environ.get("RAGFORGE_HNSW_M", "16")),
        )
        self.index.add_items(vectors, list(range(len(vectors))))
        self.index.set_ef(int(os.environ.get("RAGFORGE_HNSW_EF_SEARCH", "64")))

    def search(self, query_vector: list[float], *, top_k: int) -> tuple[list[float], list[int]]:
        if not self.vectors:
            return [], []
        labels, distances = self.index.knn_query(query_vector, k=min(top_k, len(self.vectors)))
        ranking = [int(label) for label in labels[0]]
        scores = [-1.0 for _ in self.vectors]
        for label, distance in zip(labels[0], distances[0], strict=True):
            scores[int(label)] = round(1.0 - float(distance), 6)
        return scores, ranking


def build_vector_index(vectors: list[list[float]]) -> VectorIndex:
    selected = os.environ.get("RAGFORGE_VECTOR_INDEX", "brute_force").lower().replace("-", "_")
    if selected in {"brute_force", "bruteforce", "exact"} or not vectors:
        return BruteForceVectorIndex(vectors)
    if selected in {"hnsw", "hnswlib", "ann"}:
        return HnswVectorIndex(vectors)
    raise ValueError(f"未知向量索引后端：{selected}")
