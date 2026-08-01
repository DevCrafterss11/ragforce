from __future__ import annotations

from pathlib import Path

import pytest

from ragforge.engines import CrossEncoderReranker, SentenceTransformerEmbedding


def _snapshot(model: str) -> Path:
    snapshots = Path("data/models") / f"models--{model.replace('/', '--')}" / "snapshots"
    candidates = sorted(path for path in snapshots.glob("*") if path.is_dir())
    if not candidates:
        pytest.skip(f"本地未缓存真实模型 {model}")
    return candidates[-1]


@pytest.mark.integration
def test_real_bge_embedding_and_cross_encoder() -> None:
    embedding = SentenceTransformerEmbedding(str(_snapshot("BAAI/bge-small-zh-v1.5")))
    vectors = embedding.encode_many(["车险理赔需要事故证明", "苹果香蕉天气"])
    assert len(vectors) == 2 and len(vectors[0]) >= 384
    assert embedding.cosine(vectors[0], vectors[0]) == pytest.approx(1.0, abs=1e-5)

    reranker = CrossEncoderReranker(str(_snapshot("BAAI/bge-reranker-base")))
    scores = reranker.score_many(
        "车险理赔需要什么材料",
        ["车险理赔需要事故证明和费用单据", "今天天气晴朗适合散步"],
    )
    assert scores[0] > scores[1]
