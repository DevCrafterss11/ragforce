from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ragforge.corpus import (
    SourceManifestError,
    download_official_sources,
    ingest_official_sources,
    load_authoritative_source_manifest,
    write_download_report,
)
from ragforge.service import RagForgeService


def _manifest() -> dict[str, object]:
    return {
        "schema_version": 2,
        "corpus_name": "test",
        "language": "zh-CN",
        "jurisdiction": "CN",
        "allowed_hosts": ["publisher.example"],
        "sources": [{
            "id": "official_clause",
            "title": "测试保险示范条款",
            "publisher": "测试发布机构",
            "source_class": "public_model_clause",
            "url": "https://publisher.example/files/clause.txt",
            "landing_page": "https://publisher.example/notices/clause",
            "published_at": "2026-01-01",
            "format": "txt",
            "language": "zh-CN",
            "jurisdiction": "CN",
            "content_origin": "publisher_original",
        }],
    }


def test_authoritative_manifest_rejects_generated_or_incomplete_sources(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    invalid = _manifest()
    invalid["sources"][0]["content_origin"] = "llm_generated"  # type: ignore[index]
    path.write_text(json.dumps(invalid, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SourceManifestError, match="发布方原始文件"):
        load_authoritative_source_manifest(path)

    invalid = _manifest()
    del invalid["sources"][0]["published_at"]  # type: ignore[index]
    path.write_text(json.dumps(invalid, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SourceManifestError, match="published_at"):
        load_authoritative_source_manifest(path)


def test_download_report_and_ingest_preserve_source_provenance(tmp_path: Path, monkeypatch) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(_manifest(), ensure_ascii=False), encoding="utf-8")
    payload = ("测试保险条款：发生保险事故后应及时通知保险人。" * 32).encode("utf-8")

    class FakeResponse:
        content = payload
        url = "https://publisher.example/cdn/clause.txt"
        headers = {"content-type": "text/plain", "etag": "test-etag", "last-modified": "Thu, 01 Jan 2026 00:00:00 GMT"}

        def raise_for_status(self) -> None:
            return None

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str) -> FakeResponse:
            assert url == "https://publisher.example/files/clause.txt"
            return FakeResponse()

    monkeypatch.setattr("ragforge.corpus.httpx.Client", FakeClient)
    report = download_official_sources(manifest_path, tmp_path / "raw")
    assert report[0]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report[0]["final_url"] == "https://publisher.example/cdn/clause.txt"
    assert report[0]["published_at"] == "2026-01-01"
    assert report[0]["downloaded_at"]

    report_path = tmp_path / "download_report.json"
    write_download_report(report_path, report)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["document_count"] == 1
    assert persisted["documents"][0]["source_url"] == "https://publisher.example/files/clause.txt"

    service = RagForgeService(tmp_path / "corpus.db", embedding_backend="hash", reranker_backend="lexical")
    ingested = ingest_official_sources(service, report)
    assert ingested[0]["document_id"] == "official_official_clause"
    version = service.repository.get_active_version("official_official_clause")
    assert version is not None
    assert version["metadata"]["published_at"] == "2026-01-01"
    assert version["metadata"]["raw_sha256"] == hashlib.sha256(payload).hexdigest()
    assert version["metadata"]["content_origin"] == "publisher_original"


def test_ingest_rejects_tampered_authoritative_source(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("保险条款原文", encoding="utf-8")
    record = _manifest()["sources"][0].copy()  # type: ignore[index]
    record.update({
        "local_path": str(source),
        "sha256": "0" * 64,
        "downloaded_at": datetime.now(UTC).isoformat(),
    })
    service = RagForgeService(tmp_path / "corpus.db", embedding_backend="hash", reranker_backend="lexical")
    with pytest.raises(SourceManifestError, match="校验失败"):
        ingest_official_sources(service, [record])

    record["content_origin"] = "llm_generated"
    with pytest.raises(SourceManifestError, match="发布方原始文件"):
        ingest_official_sources(service, [record])


def test_ingest_rejects_empty_extracted_official_content(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("", encoding="utf-8")
    record = _manifest()["sources"][0].copy()  # type: ignore[index]
    record.update({
        "local_path": str(source),
        "sha256": hashlib.sha256(b"").hexdigest(),
        "downloaded_at": datetime.now(UTC).isoformat(),
    })
    service = RagForgeService(tmp_path / "corpus.db", embedding_backend="hash", reranker_backend="lexical")
    with pytest.raises(SourceManifestError, match="未提取到可用文本"):
        ingest_official_sources(service, [record])
