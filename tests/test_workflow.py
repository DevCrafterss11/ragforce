from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["RAGFORGE_EMBEDDING"] = "hash"
os.environ["RAGFORGE_RERANKER"] = "lexical"

from ragforge import api
from ragforge.models import SearchRequest
from ragforge.service import RagForgeService


def build_service(tmp_path: Path) -> RagForgeService:
    service = RagForgeService(tmp_path / "test.db", embedding_backend="hash", reranker_backend="lexical")
    service.generator.api_key = None
    return service


def test_ingest_deduplicate_version_search_and_delete(tmp_path: Path) -> None:
    service = build_service(tmp_path)
    source = tmp_path / "保险说明.txt"
    source.write_text("发生保险事故后，应当及时通知保险人并保留相关证明材料。", encoding="utf-8")
    metadata = {"stored_path": str(source), "original_filename": source.name}

    first = service.ingest_path(source, document_id="policy", metadata=metadata)
    duplicate = service.ingest_path(source, document_id="policy", metadata=metadata)
    source.write_text("发生保险事故后，应当在四十八小时内通知保险人并保留证明材料。", encoding="utf-8")
    second = service.ingest_path(source, document_id="policy", metadata=metadata)

    assert first.version_no == 1
    assert duplicate.deduplicated is True
    assert duplicate.version_id == first.version_id
    assert second.version_no == 2
    result = service.search(SearchRequest(query="保险事故如何通知", rerank=False))
    assert result.evidence
    assert result.evidence[0].anchor.document_id == "policy"
    assert service.stats()["document_count"] == 1
    service.delete_document("policy")
    assert service.stats()["document_count"] == 0


def test_async_upload_download_reprocess_and_delete(tmp_path: Path, monkeypatch) -> None:
    service = build_service(tmp_path)
    monkeypatch.setattr(api, "service", service)
    monkeypatch.setenv("RAGFORGE_UPLOAD_DIR", str(tmp_path / "uploads"))
    client = TestClient(api.app)

    response = client.post(
        "/documents/upload",
        files={"file": ("理赔指南.txt", "理赔申请应提交事故证明和费用单据。", "text/plain")},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    job = None
    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert job and job["status"] == "done"
    document_id = job["result"]["document_id"]

    download = client.get(f"/documents/{document_id}/download")
    assert download.status_code == 200
    assert "事故证明" in download.content.decode("utf-8")

    reprocess = client.post(f"/documents/{document_id}/reprocess")
    assert reprocess.status_code == 202
    reprocess_job_id = reprocess.json()["job_id"]
    for _ in range(100):
        reprocess_job = client.get(f"/jobs/{reprocess_job_id}").json()
        if reprocess_job["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert reprocess_job["status"] == "done"
    delete = client.delete(f"/documents/{document_id}")
    assert delete.status_code == 204


def test_health_and_evaluation_history(tmp_path: Path, monkeypatch) -> None:
    service = build_service(tmp_path)
    monkeypatch.setattr(api, "service", service)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/evaluations").json() == []
    assert client.delete("/documents/..").status_code in {400, 404}


def test_generated_answer_without_evidence_id_falls_back_to_cited_evidence(tmp_path: Path) -> None:
    service = build_service(tmp_path)
    source = tmp_path / "claims.txt"
    source.write_text("理赔需要事故证明。", encoding="utf-8")
    service.ingest_path(source, document_id="claims")
    service.generator.api_key = "test-only"
    service.generator.model = "test-model"
    service.generator.answer = lambda question, context: "理赔需要提交材料。"  # type: ignore[method-assign]

    result = service.ask(SearchRequest(query="理赔需要什么", rerank=False))
    assert result.grounded is True
    assert result.model == "extractive-fallback"
    assert "已自动切换为可核验的原文证据" in result.answer
    assert "chk_" in result.answer


def test_ingest_job_recovery_and_document_race_guard(tmp_path: Path, monkeypatch) -> None:
    service = build_service(tmp_path)
    source = tmp_path / "race.txt"
    source.write_text("理赔材料。", encoding="utf-8")
    service.ingest_path(source, document_id="race", metadata={"stored_path": str(source)})
    payload = {"document_id": "race", "path": str(source)}
    service.repository.create_ingest_job("job_recovery", payload)
    assert service.repository.claim_ingest_job("job_recovery") is True
    service.repository.requeue_interrupted_jobs()
    assert service.repository.get_ingest_job("job_recovery")["status"] == "queued"

    monkeypatch.setattr(api, "service", service)
    client = TestClient(api.app)
    assert client.delete("/documents/race").status_code == 409
    assert client.post("/documents/race/reprocess").status_code == 409
