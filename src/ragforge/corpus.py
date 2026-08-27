"""Download, ingest and evaluate auditable public insurance sources."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ragforge.models import BenchmarkItem, BenchmarkRequest, IngestDocumentRequest
from ragforge.parsers import parse_path
from ragforge.service import RagForgeService


AUTHORITATIVE_SOURCE_CLASSES = {
    "financial_regulator",
    "industry_association",
    "public_model_clause",
    "insurer_product_clause",
}
_REQUIRED_SOURCE_FIELDS = {
    "id",
    "title",
    "publisher",
    "source_class",
    "url",
    "landing_page",
    "published_at",
    "format",
    "language",
    "jurisdiction",
    "content_origin",
}


class SourceManifestError(ValueError):
    """The source cannot enter the authoritative Chinese corpus."""


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _source_host(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise SourceManifestError(f"来源 URL 必须是 HTTPS：{url}")
    return parsed.hostname.lower()


def _is_allowed_host(host: str, allowed_hosts: set[str]) -> bool:
    return any(host == allowed or host.endswith(f".{allowed}") for allowed in allowed_hosts)


def _validate_source_fields(source: dict[str, Any], *, allowed_hosts: set[str] | None = None) -> None:
    non_string_fields = sorted(field for field in _REQUIRED_SOURCE_FIELDS if not isinstance(source.get(field), str))
    if non_string_fields:
        raise SourceManifestError(f"来源字段必须是字符串：{', '.join(non_string_fields)}")
    missing = sorted(field for field in _REQUIRED_SOURCE_FIELDS if not str(source.get(field, "")).strip())
    if missing:
        raise SourceManifestError(f"来源 {source.get('id', '<unknown>')} 缺少字段：{', '.join(missing)}")
    source_id = str(source["id"])
    if not source_id.replace("_", "").replace("-", "").isalnum():
        raise SourceManifestError(f"来源 id 不合法：{source_id}")
    if source["source_class"] not in AUTHORITATIVE_SOURCE_CLASSES:
        raise SourceManifestError(f"来源 {source_id} 不属于允许的权威类型")
    if source["language"] != "zh-CN" or source["jurisdiction"] != "CN":
        raise SourceManifestError(f"来源 {source_id} 不是中文中国大陆语料")
    if source["content_origin"] != "publisher_original":
        raise SourceManifestError(f"来源 {source_id} 不是发布方原始文件，拒绝入库")
    if source["format"] not in {"pdf", "html", "txt"}:
        raise SourceManifestError(f"来源 {source_id} 格式不受支持：{source['format']}")
    try:
        date.fromisoformat(str(source["published_at"]))
    except ValueError as exc:
        raise SourceManifestError(f"来源 {source_id} 的发布日期必须为 YYYY-MM-DD") from exc
    for field in ("url", "landing_page"):
        host = _source_host(str(source[field]))
        if allowed_hosts is not None and not _is_allowed_host(host, allowed_hosts):
            raise SourceManifestError(f"来源 {source_id} 的 {field} 不在 allowlist：{host}")


def load_authoritative_source_manifest(path: str | Path) -> dict[str, Any]:
    """Load only auditable, Chinese, publisher-original corpus sources."""

    manifest = _read_json(path)
    if manifest.get("schema_version") != 2:
        raise SourceManifestError("权威语料清单必须使用 schema_version=2")
    if manifest.get("language") != "zh-CN" or manifest.get("jurisdiction") != "CN":
        raise SourceManifestError("权威语料清单只接受 zh-CN / CN 来源")
    allowed_hosts = {str(host).lower().strip() for host in manifest.get("allowed_hosts", []) if str(host).strip()}
    if not allowed_hosts:
        raise SourceManifestError("权威语料清单必须声明 allowed_hosts")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise SourceManifestError("权威语料清单至少需要一份来源")

    source_ids: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise SourceManifestError("每个来源必须是 JSON 对象")
        source_id = str(source["id"])
        if source_id in source_ids:
            raise SourceManifestError(f"来源 id 重复：{source_id}")
        _validate_source_fields(source, allowed_hosts=allowed_hosts)
        source_ids.add(source_id)
    return manifest


def write_download_report(path: str | Path, report: list[dict[str, Any]]) -> None:
    """Persist a local audit artifact without checking raw third-party files into Git."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    temporary.write_text(json.dumps({
        "schema_version": 2,
        "generated_at": datetime.now(UTC).isoformat(),
        "document_count": len(report),
        "documents": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)


def _validate_downloaded_payload(source: dict[str, Any], payload: bytes) -> None:
    if len(payload) < 512:
        raise SourceManifestError(f"下载内容异常短：{source['url']}")
    if source["format"] == "pdf" and not payload.startswith(b"%PDF-"):
        raise SourceManifestError(f"来源 {source['id']} 下载结果不是 PDF 原文")


def download_official_sources(manifest_path: str | Path, destination: str | Path) -> list[dict[str, Any]]:
    """Fetch publisher-original Chinese sources and record immutable provenance."""

    manifest = load_authoritative_source_manifest(manifest_path)
    allowed_hosts = {str(host).lower().strip() for host in manifest["allowed_hosts"]}
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    report = []
    # Fetch publisher files directly. A machine proxy must not replace or alter an authoritative source.
    with httpx.Client(
        follow_redirects=True,
        timeout=60,
        trust_env=False,
        headers={"User-Agent": "Mozilla/5.0 (compatible; RAGForge authoritative-corpus-downloader/0.1)"},
    ) as client:
        for source in manifest["sources"]:
            output = target / _motor_insurance_destination(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            try:
                response = client.get(source["url"])
                response.raise_for_status()
            except httpx.HTTPError as exc:
                report.append({**source, "source_url": source["url"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                continue
            final_url = str(response.url)
            if not _is_allowed_host(_source_host(final_url), allowed_hosts):
                raise SourceManifestError(f"来源 {source['id']} 重定向到不在 allowlist 的地址")
            try:
                _validate_downloaded_payload(source, response.content)
            except SourceManifestError as exc:
                report.append({**source, "source_url": source["url"], "status": "failed", "error": str(exc)})
                continue
            temporary = output.with_suffix(f"{output.suffix}.part")
            temporary.write_bytes(response.content)
            temporary.replace(output)
            report.append({
                **source,
                "status": "downloaded",
                "source_url": source["url"],
                "final_url": final_url,
                "local_path": str(output.resolve()),
                "bytes": len(response.content),
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "downloaded_at": datetime.now(UTC).isoformat(),
                "content_type": response.headers.get("content-type", ""),
                "etag": response.headers.get("etag", ""),
                "last_modified": response.headers.get("last-modified", ""),
            })
    return report


def _motor_insurance_destination(source: dict[str, Any]) -> Path:
    """Route motor-insurance sources into the numbered corpus layer."""
    title = str(source.get("title", ""))
    source_class = str(source.get("source_class", ""))
    topic = str(source.get("topic", ""))
    if "司法解释" in title or "指导性案例" in title or "典型案例" in title:
        layer = "09_authoritative_backbone/judicial_interpretations"
    elif "标准" in title or source_class in {"national_standard", "financial_standard", "industry_standard"}:
        layer = "09_authoritative_backbone/standards"
    elif "法律" in title or "条例" in title or "法规" in title:
        layer = "05_laws"
    elif "新能源" in title:
        layer = "03_nev"
    elif "交强险" in title:
        layer = "02_compulsory"
    elif "示范条款" in title or "专属条款" in title:
        layer = "01_model_clauses"
    elif source_class == "financial_regulator" or "监管" in title or "通知" in title:
        layer = "06_regulations"
    elif topic in {"claim", "claims"} or "理赔" in title or "承保" in title:
        layer = "04_claims"
    elif source_class in {"insurer_product", "insurer_document", "insurer_product_clause"}:
        layer = "07_insurer_documents"
    else:
        layer = "08_iachina_extended"
    return Path(layer) / f"{source['id']}.{source['format']}"


def ingest_official_sources(service: RagForgeService, download_report: list[dict[str, Any]], *, enable_ocr: bool = False) -> list[dict[str, Any]]:
    """Ingest downloaded public files with their immutable URL/checksum provenance."""

    output = []
    for source in download_report:
        if not isinstance(source, dict):
            raise SourceManifestError("下载报告中的来源必须是 JSON 对象")
        _validate_source_fields(source)
        missing = sorted(field for field in (*_REQUIRED_SOURCE_FIELDS, "local_path", "sha256", "downloaded_at") if not str(source.get(field, "")).strip())
        if missing:
            raise SourceManifestError(f"下载报告缺少字段：{', '.join(missing)}")
        source_path = Path(str(source["local_path"]))
        if not source_path.is_file():
            raise SourceManifestError(f"来源文件不存在：{source_path}")
        actual_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if actual_sha256 != source["sha256"]:
            raise SourceManifestError(f"来源文件校验失败：{source['id']}")
        final_url = str(source.get("final_url", source["url"]))
        _source_host(final_url)
        document_id = f"official_{source['id']}"
        if service.repository.get_document(document_id) is not None:
            output.append({"source_id": source["id"], "document_id": document_id, "skipped_existing": True})
            continue
        parsed = parse_path(source_path, enable_ocr=enable_ocr)
        if not parsed.content.strip():
            raise SourceManifestError(
                f"来源 {source['id']} 未提取到可用文本；请启用 OCR 后重新审核，或在来源排除清单中替换该文件"
            )
        request = IngestDocumentRequest(
            title=source["title"], content=parsed.content, source_uri=source["url"], format=parsed.format,
            document_id=document_id, metadata={
                "publisher": source["publisher"], "source_class": source["source_class"],
                "landing_page": source["landing_page"], "published_at": source["published_at"],
                "downloaded_at": source["downloaded_at"], "raw_sha256": source["sha256"],
                "source_url": source.get("source_url", source["url"]), "final_url": source.get("final_url", source["url"]),
                "content_origin": source["content_origin"], "language": source["language"],
                "jurisdiction": source["jurisdiction"], "license_note": "公开来源；使用前请按原发布方条款确认再分发与生产使用权限。",
            },
        )
        result = service._ingest_blocks(request, list(parsed.blocks))
        output.append({"source_id": source["id"], **result.model_dump()})
    return output


def resolve_anchor_benchmark(service: RagForgeService, benchmark_path: str | Path) -> tuple[dict[str, Any], list[BenchmarkItem]]:
    """Resolve human-reviewed text/page anchors against the active live corpus."""

    specification = _read_json(benchmark_path)
    schema_version = int(specification.get("schema_version", 1))
    chunks = service.repository.active_chunks()
    chunks_by_id = {str(chunk["id"]): chunk for chunk in chunks}
    items = []
    unresolved = []
    for row in specification["items"]:
        answerable = bool(row.get("answerable", True))
        if schema_version >= 2:
            review = row.get("review") or {}
            if not str(review.get("reviewer", "")).strip():
                raise ValueError("v2 benchmark 存在未记录人工审核人的样本")
            if not str(review.get("reviewed_at", "")).strip():
                raise ValueError("v2 benchmark 存在未记录审核时间的样本")
            if not str(row.get("reference_answer", "")).strip():
                raise ValueError("v2 benchmark 样本必须包含参考答案")
            if not str(row.get("category", "")).strip():
                raise ValueError("v2 benchmark 样本必须包含问题类别")
            anchors = list(row.get("anchors", []))
        else:
            anchors = [row]
        if not answerable:
            if anchors:
                raise ValueError("无答案 benchmark 样本不能声明证据锚点")
            items.append(BenchmarkItem(
                query=row["query"],
                answerable=False,
                reference_answer=str(row.get("reference_answer", "")),
                key_facts=list(row.get("key_facts", [])),
                category=str(row.get("category", "unanswerable")),
            ))
            continue
        if not anchors:
            unresolved.append(row)
            continue
        if schema_version >= 2 and not row.get("key_facts"):
            raise ValueError("v2 可回答 benchmark 样本必须包含关键事实")
        resolved_ids: list[str] = []
        anchor_failed = False
        for anchor in anchors:
            matches = [
                str(chunk["id"])
                for chunk in chunks
                if (not anchor.get("document_id") or chunk["document_id"] == anchor["document_id"])
                and chunk["document_title"] == anchor["document_title"]
                and (anchor.get("page") is None or chunk["page"] == anchor["page"])
                and (not anchor.get("heading") or chunk["heading"] == anchor["heading"])
                and anchor["contains"] in str(chunk["text"])
            ]
            if not matches:
                anchor_failed = True
                break
            resolved_ids.extend(matches)
        if anchor_failed:
            unresolved.append(row)
            continue
        items.append(BenchmarkItem(
            query=row["query"],
            gold_chunk_ids=list(dict.fromkeys(resolved_ids)),
            answerable=True,
            reference_answer=str(row.get("reference_answer", "")),
            key_facts=list(row.get("key_facts", [])),
            category=str(row.get("category", "uncategorized")),
            dimensions={
                **{
                    key: str(value)
                    for key, value in dict(chunks_by_id[resolved_ids[0]].get("document_metadata", {})).items()
                    if key in {"source_class", "insurance_type", "status"}
                    and str(value).strip()
                },
                **{
                    str(key): str(value)
                    for key, value in dict(row.get("dimensions", {})).items()
                    if str(key).strip() and str(value).strip()
                },
            },
        ))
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
