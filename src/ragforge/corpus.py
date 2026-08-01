"""Download, ingest and evaluate auditable public insurance sources."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from ragforge.models import BenchmarkItem, BenchmarkRequest, IngestDocumentRequest
from ragforge.parsers import parse_path
from ragforge.service import RagForgeService


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download_official_sources(manifest_path: str | Path, destination: str | Path) -> list[dict[str, Any]]:
    """Fetch the exact source URLs and record a checksum for every artifact."""

    manifest = _read_json(manifest_path)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    report = []
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for source in manifest["sources"]:
            output = target / f"{source['id']}.{source['format']}"
            response = client.get(source["url"])
            response.raise_for_status()
            if len(response.content) < 512:
                raise RuntimeError(f"下载内容异常短：{source['url']}")
            output.write_bytes(response.content)
            report.append({
                **source,
                "local_path": str(output.resolve()),
                "bytes": len(response.content),
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "downloaded_at": datetime.now(UTC).isoformat(),
            })
    return report


def ingest_official_sources(service: RagForgeService, download_report: list[dict[str, Any]], *, enable_ocr: bool = False) -> list[dict[str, Any]]:
    """Ingest downloaded public files with their immutable URL/checksum provenance."""

    output = []
    for source in download_report:
        document_id = f"official_{source['id']}"
        if service.repository.get_document(document_id) is not None:
            output.append({"source_id": source["id"], "document_id": document_id, "skipped_existing": True})
            continue
        parsed = parse_path(source["local_path"], enable_ocr=enable_ocr)
        request = IngestDocumentRequest(
            title=source["title"], content=parsed.content, source_uri=source["url"], format=parsed.format,
            document_id=document_id, metadata={
                "publisher": source["publisher"], "landing_page": source["landing_page"], "sha256": source["sha256"],
                "downloaded_at": source["downloaded_at"], "license_note": "公开来源；使用前请按原发布方条款确认再分发与生产使用权限。",
            },
        )
        result = service._ingest_blocks(request, list(parsed.blocks))
        output.append({"source_id": source["id"], **result.model_dump()})
    return output


def resolve_anchor_benchmark(service: RagForgeService, benchmark_path: str | Path) -> tuple[dict[str, Any], list[BenchmarkItem]]:
    """Resolve human-reviewed text/page anchors against the active live corpus."""

    specification = _read_json(benchmark_path)
    chunks = service.repository.active_chunks()
    items = []
    unresolved = []
    for row in specification["items"]:
        matches = [
            str(chunk["id"]) for chunk in chunks
            if chunk["document_title"] == row["document_title"]
            and chunk["page"] == row["page"]
            and row["contains"] in str(chunk["text"])
        ]
        if not matches:
            unresolved.append(row)
        else:
            items.append(BenchmarkItem(query=row["query"], gold_chunk_ids=matches))
    if unresolved:
        raise ValueError(f"{len(unresolved)} 个 benchmark 锚点未匹配；请确认已下载的原文版本与 chunk 参数。")
    return specification, items


def evaluate_anchor_benchmark(
    service: RagForgeService,
    benchmark_path: str | Path,
    *,
    top_k: int = 3,
    candidate_k: int = 100,
    strategy: str = "rrf",
    rerank: bool = True,
) -> dict[str, Any]:
    """Resolve human-reviewed page/text anchors to live chunk IDs before evaluation."""

    specification, items = resolve_anchor_benchmark(service, benchmark_path)
    report = service.evaluate(BenchmarkRequest(
        dataset_name=specification["dataset_name"],
        items=items,
        top_k=top_k,
        candidate_k=candidate_k,
        strategy=strategy,
        rerank=rerank,
    ))
    return {"provenance": specification["provenance"], "metrics": report.model_dump()}
