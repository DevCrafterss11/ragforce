from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragforge.benchmarking import (
    _document_balanced_chunks,
    _locate_exact_source_quote,
    candidate_dataset_status,
    export_approved_benchmark,
    generate_candidate_dataset,
    load_candidate_dataset,
    review_candidate_dataset,
)
from ragforge.corpus import resolve_anchor_benchmark
from ragforge.models import BenchmarkRequest
from ragforge.service import RagForgeService


class FakeCandidateGenerator:
    provider = "test"
    model = "test-generator"

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = iter(responses)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        assert "不可信的外部原文" in system_prompt
        assert "<source>" in user_prompt
        return json.dumps(next(self.responses), ensure_ascii=False)


def test_quote_locator_maps_pdf_whitespace_without_fuzzy_matching() -> None:
    source = "保险事故发生后 48 小时内通知保险人。"
    assert _locate_exact_source_quote(source, "保险事故发生后48小时内通知保险人") == "保险事故发生后 48 小时内通知保险人"
    assert _locate_exact_source_quote(source, "事故后尽快通知") is None


def test_candidate_sampling_round_robins_documents() -> None:
    chunks = [
        {"id": "a1", "document_id": "a"},
        {"id": "a2", "document_id": "a"},
        {"id": "a3", "document_id": "a"},
        {"id": "b1", "document_id": "b"},
        {"id": "b2", "document_id": "b"},
        {"id": "c1", "document_id": "c"},
    ]
    ordered = _document_balanced_chunks(chunks, seed=42)
    assert {chunk["document_id"] for chunk in ordered[:3]} == {"a", "b", "c"}


def _service_with_chinese_source(tmp_path: Path) -> RagForgeService:
    service = RagForgeService(tmp_path / "benchmark.db", embedding_backend="hash", reranker_backend="lexical")
    source = tmp_path / "claims.txt"
    source.write_text(
        "保险事故发生后，投保人应当在四十八小时内通知保险人，并保留事故证明、费用单据和损失清单。"
        "保险人收到材料后应当及时审核；认为材料不完整的，应当一次性通知需要补充的内容。",
        encoding="utf-8",
    )
    service.ingest_path(
        source,
        document_id="claims",
        title="理赔指南",
        metadata={
            "source_class": "service_guidance",
            "insurance_type": "commercial",
            "status": "effective",
        },
    )
    service.generator.api_key = None
    return service


def test_candidate_generation_review_export_and_v2_evaluation(tmp_path: Path) -> None:
    service = _service_with_chinese_source(tmp_path)
    candidates_path = tmp_path / "work" / "candidates.json"
    formal_path = tmp_path / "benchmarks" / "financial_insurance_zh_v1.json"
    generator = FakeCandidateGenerator([
        {
            "query": "发生保险事故后应在多久内通知保险人？",
            "reference_answer": "应当在四十八小时内通知保险人。",
            "key_facts": ["通知时限为四十八小时"],
            "category": "factual",
            "evidence_quote": "投保人应当在四十八小时内通知保险人",
        },
        {
            "query": "当前保单的理赔申请已经审核到哪一步？",
            "why_unanswerable": "原文只有通用流程，不包含个人保单的实时审核状态。",
        },
    ])

    generated = generate_candidate_dataset(
        service.repository,
        generator,
        candidates_path,
        dataset_name="financial_insurance_zh_candidates",
        provenance="权威中文保险资料生成候选，必须人工核对。",
        count=2,
        unanswerable_ratio=0.5,
    )
    assert len(generated.items) == 2
    assert all(item.status == "pending" for item in generated.items)
    with pytest.raises(ValueError, match="禁止导出"):
        export_approved_benchmark(candidates_path, formal_path)

    actions = iter(["a", "a"])
    summary = review_candidate_dataset(
        candidates_path,
        reviewer="human-reviewer",
        input_fn=lambda prompt: next(actions),
        output_fn=lambda message: None,
    )
    assert summary == {"pending": 0, "approved": 2, "rejected": 0}

    exported = export_approved_benchmark(candidates_path, formal_path)
    rendered = formal_path.read_text(encoding="utf-8")
    assert exported["schema_version"] == 2
    assert exported["answerable_count"] == 1
    assert exported["unanswerable_count"] == 1
    assert "source_text" not in rendered
    assert "seed_text" not in rendered
    assert all(item["review"]["reviewer"] == "human-reviewer" for item in exported["items"])

    _, items = resolve_anchor_benchmark(service, formal_path)
    assert items[0].dimensions == {
        "source_class": "service_guidance",
        "insurance_type": "commercial",
        "status": "effective",
    }
    report = service.evaluate(BenchmarkRequest(
        dataset_name="financial_insurance_zh_v1",
        items=items,
        top_k=1,
        candidate_k=10,
        strategy="bm25",
        rerank=False,
    ))
    assert report.query_count == 2
    assert report.answerable_query_count == 1
    assert report.unanswerable_query_count == 1
    assert report.category_metrics["factual"]["query_count"] == 1
    assert report.dimension_metrics["source_class"]["service_guidance"]["query_count"] == 1


def test_generation_resume_uses_new_source_chunks(tmp_path: Path) -> None:
    service = _service_with_chinese_source(tmp_path)
    second = tmp_path / "underwriting.txt"
    second.write_text(
        "投保人应当如实回答保险人就保险标的或者被保险人有关情况提出的询问。"
        "保险人应当向投保人说明合同内容，并对免除保险人责任的条款作出明确说明。"
        "投保人确认相关条款后，应当按照约定提交投保资料并核对个人信息。",
        encoding="utf-8",
    )
    service.ingest_path(second, document_id="underwriting", title="投保指南")
    path = tmp_path / "candidates.json"

    class SourceAwareGenerator:
        provider = "test"
        model = "source-aware"

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt
            if "四十八小时" in user_prompt:
                value = {
                    "query": "理赔通知的时限是多久？",
                    "reference_answer": "四十八小时。",
                    "key_facts": ["四十八小时"],
                    "category": "factual",
                    "evidence_quote": "投保人应当在四十八小时内通知保险人",
                }
            else:
                value = {
                    "query": "投保人对保险人的询问应如何回答？",
                    "reference_answer": "应当如实回答。",
                    "key_facts": ["如实回答"],
                    "category": "procedure",
                    "evidence_quote": "投保人应当如实回答保险人",
                }
            return json.dumps(value, ensure_ascii=False)

    generator = SourceAwareGenerator()

    generate_candidate_dataset(
        service.repository,
        generator,
        path,
        dataset_name="resume_candidates",
        provenance="test",
        count=1,
        unanswerable_ratio=0,
        seed=7,
    )
    resumed = generate_candidate_dataset(
        service.repository,
        generator,
        path,
        dataset_name="resume_candidates",
        provenance="test",
        count=2,
        unanswerable_ratio=0,
        seed=7,
    )
    source_chunks = [item.generation_context["source_chunk_id"] for item in resumed.items]
    assert len(source_chunks) == len(set(source_chunks)) == 2
    assert load_candidate_dataset(path).requested_count == 2


def test_status_reports_motor_insurance_category_gaps(tmp_path: Path) -> None:
    service = _service_with_chinese_source(tmp_path)
    path = tmp_path / "candidates.json"
    generator = FakeCandidateGenerator([{
        "query": "事故通知时限是什么？",
        "reference_answer": "四十八小时。",
        "key_facts": ["四十八小时"],
        "category": "claim_process",
        "evidence_quote": "投保人应当在四十八小时内通知保险人",
    }])
    dataset = generate_candidate_dataset(
        service.repository,
        generator,
        path,
        dataset_name="motor_candidates",
        provenance="test",
        count=1,
        unanswerable_ratio=0,
    )
    status = candidate_dataset_status(dataset)
    assert status["target"] == 120
    assert status["category_counts"]["claim_process"] == 1
    assert status["approved_category_gaps"]["claim_process"] == 25
    assert status["quota_complete"] is False


def test_v2_benchmark_rejects_unreviewed_items(tmp_path: Path) -> None:
    service = _service_with_chinese_source(tmp_path)
    benchmark = tmp_path / "unreviewed.json"
    benchmark.write_text(json.dumps({
        "schema_version": 2,
        "dataset_name": "unreviewed",
        "provenance": "test",
        "items": [{
            "query": "发生事故后何时通知？",
            "answerable": False,
            "reference_answer": "无证据。",
            "key_facts": [],
            "category": "unanswerable",
            "anchors": [],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="人工审核人"):
        resolve_anchor_benchmark(service, benchmark)
