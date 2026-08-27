"""Pydantic contracts for ingestion, retrieval, answers, and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class IngestDocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1)
    source_uri: str = ""
    format: str = "text"
    document_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int = Field(default=500, ge=120, le=3000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)
    enable_ocr: bool = False


class DocumentVersionResponse(BaseModel):
    document_id: str
    version_id: str
    version_no: int
    chunk_count: int
    deduplicated: bool = False


class SystemStats(BaseModel):
    document_count: int
    version_count: int
    active_chunk_count: int
    evaluation_count: int
    latest_evaluation: dict[str, Any] | None = None


class CitationAnchor(BaseModel):
    evidence_id: str
    document_id: str
    document_title: str
    version_no: int
    page: int | None = None
    heading: str = ""
    start_char: int
    end_char: int
    source_type: str = "text"
    table_html: list[str] = Field(default_factory=list)
    start_time: str | None = None
    end_time: str | None = None


class Evidence(BaseModel):
    anchor: CitationAnchor
    text: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float = 0.0
    verified: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=100, ge=1, le=200)
    strategy: Literal["bm25", "vector", "score", "rrf"] = "rrf"
    rerank: bool = True


class SearchResponse(BaseModel):
    query: str
    strategy: str
    latency_ms: float
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    evidence: list[Evidence]


class AskResponse(BaseModel):
    answer: str
    evidence: list[Evidence]
    grounded: bool
    model: str = "extractive"
    latency_ms: float = 0.0
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    verification_status: Literal["verified", "partial", "not_assessed", "failed"] = "not_assessed"
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)


class BenchmarkItem(BaseModel):
    query: str = Field(min_length=1)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    answerable: bool = True
    reference_answer: str = ""
    key_facts: list[str] = Field(default_factory=list)
    category: str = "uncategorized"
    dimensions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def answerable_items_need_gold_evidence(self) -> "BenchmarkItem":
        if self.answerable and not self.gold_chunk_ids:
            raise ValueError("可回答 benchmark 样本必须包含 gold_chunk_ids")
        if not self.answerable and self.gold_chunk_ids:
            raise ValueError("无答案 benchmark 样本不能包含 gold_chunk_ids")
        return self


class BenchmarkRequest(BaseModel):
    dataset_name: str = "ad_hoc"
    items: list[BenchmarkItem] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=100, ge=1, le=200)
    strategy: Literal["bm25", "vector", "score", "rrf"] = "rrf"
    rerank: bool = True

    @model_validator(mode="after")
    def require_retrieval_items(self) -> "BenchmarkRequest":
        if not any(item.answerable for item in self.items):
            raise ValueError("检索评测至少需要一条可回答样本")
        return self


class BenchmarkResponse(BaseModel):
    dataset_name: str
    query_count: int
    answerable_query_count: int
    unanswerable_query_count: int
    strategy: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_latency_ms: float
    latency_count: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    category_metrics: dict[str, dict[str, float | int]] = Field(default_factory=dict)
    dimension_metrics: dict[str, dict[str, dict[str, float | int]]] = Field(default_factory=dict)
    run_id: str
