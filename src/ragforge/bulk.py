"""Auditable, resumable collection and ingestion of public web documents."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ragforge.models import IngestDocumentRequest
from ragforge.parsers import parse_path
from ragforge.service import RagForgeService


RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def allocated_bytes(path: str | Path) -> int:
    """Return actual allocated disk bytes, matching the constraint users pay for."""

    root = Path(path)
    if not root.exists():
        return 0
    files = [root] if root.is_file() else [item for item in root.rglob("*") if item.is_file()]
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    for item in files:
        stats = item.stat()
        identity = (stats.st_dev, stats.st_ino)
        if identity in seen_inodes:
            continue
        seen_inodes.add(identity)
        total += getattr(stats, "st_blocks", 0) * 512
    return total


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class _HTMLFacts(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.skip_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self.SKIP:
            self.skip_depth += 1
        if tag.lower() == "title":
            self.in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        value = re.sub(r"\s+", " ", data).strip()
        if not value or self.skip_depth:
            return
        self.text_parts.append(value)
        if self.in_title:
            self.title_parts.append(value)


@dataclass(frozen=True)
class CollectionConfig:
    destination: Path
    report_path: Path
    budget_root: Path
    target_count: int
    max_allocated_bytes: int = 2 * 1024**3
    reserve_bytes: int = 256 * 1024**2
    per_domain_interval_seconds: float = 0.25
    max_retries: int = 6
    backoff_base_seconds: float = 1.0
    max_file_bytes: int = 5 * 1024**2
    min_text_characters: int = 400
    user_agent: str = "RAGForgePublicCorpus/0.1 (+local research/evaluation)"


class ResumableCollector:
    """Sequential-by-domain downloader with persistent resume and retry telemetry."""

    def __init__(self, config: CollectionConfig, *, client: httpx.Client | None = None) -> None:
        if config.target_count < 1:
            raise ValueError("target_count 必须大于 0")
        if config.max_allocated_bytes <= config.reserve_bytes:
            raise ValueError("磁盘预算必须大于入库预留空间")
        self.config = config
        self.config.destination.mkdir(parents=True, exist_ok=True)
        self._owns_client = client is None
        self.client = client or httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(60, connect=20),
            headers={"User-Agent": config.user_agent, "Accept": "text/html,application/xhtml+xml"},
        )
        self.next_allowed: dict[str, float] = {}
        self.report = self._load_report()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _load_report(self) -> dict[str, Any]:
        if self.config.report_path.exists():
            value = json.loads(self.config.report_path.read_text(encoding="utf-8"))
            value["resumed_at"] = utc_now()
            value["target_count"] = self.config.target_count
            return value
        return {
            "schema_version": 1,
            "kind": "real_public_document_collection",
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "target_count": self.config.target_count,
            "documents": [],
            "failures": [],
            "telemetry": {
                "requests": 0,
                "http_429_count": 0,
                "retry_count": 0,
                "resume_range_requests": 0,
                "resumed_documents": 0,
                "domain_wait_seconds": 0.0,
            },
        }

    def _checkpoint(self) -> None:
        documents = self.report["documents"]
        self.report.update({
            "updated_at": utc_now(),
            "completed_count": len(documents),
            "downloaded_bytes": sum(int(row["bytes"]) for row in documents),
            "allocated_bytes_under_budget_root": allocated_bytes(self.config.budget_root),
            "max_allocated_bytes": self.config.max_allocated_bytes,
            "reserve_bytes": self.config.reserve_bytes,
            "per_domain_interval_seconds": self.config.per_domain_interval_seconds,
            "max_retries": self.config.max_retries,
        })
        _atomic_json(self.config.report_path, self.report)

    def _throttle(self, url: str) -> None:
        domain = urlparse(url).netloc.lower()
        now = time.monotonic()
        wait = max(0.0, self.next_allowed.get(domain, now) - now)
        if wait:
            time.sleep(wait)
            telemetry = self.report["telemetry"]
            telemetry["domain_wait_seconds"] = round(float(telemetry["domain_wait_seconds"]) + wait, 6)
        self.next_allowed[domain] = time.monotonic() + self.config.per_domain_interval_seconds

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError):
                return None

    def _backoff(self, attempt: int, retry_after: str | None = None) -> None:
        requested = self._retry_after_seconds(retry_after)
        exponential = self.config.backoff_base_seconds * (2 ** (attempt - 1))
        delay = requested if requested is not None else exponential + random.uniform(0, exponential * 0.2)
        time.sleep(min(delay, 60.0))
        self.report["telemetry"]["retry_count"] += 1

    def _get_sitemap(self, url: str) -> bytes:
        last_error = ""
        for attempt in range(1, self.config.max_retries + 2):
            self._throttle(url)
            try:
                response = self.client.get(url)
                self.report["telemetry"]["requests"] += 1
                if response.status_code == 429:
                    self.report["telemetry"]["http_429_count"] += 1
                if response.status_code in RETRYABLE_STATUS and attempt <= self.config.max_retries:
                    last_error = f"HTTP {response.status_code}"
                    self._backoff(attempt, response.headers.get("retry-after"))
                    continue
                response.raise_for_status()
                return response.content
            except (httpx.HTTPError, OSError) as exc:
                last_error = str(exc)
                if attempt > self.config.max_retries:
                    break
                self._backoff(attempt)
        raise RuntimeError(f"sitemap 下载失败：{url}: {last_error}")

    def discover(self, sitemap_url: str, *, path_prefixes: tuple[str, ...]) -> list[str]:
        root = ET.fromstring(self._get_sitemap(sitemap_url))
        namespace = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
        urls = [node.text.strip() for node in root.findall(f".//{namespace}loc") if node.text]
        selected = []
        for url in urls:
            parsed = urlparse(url)
            if parsed.scheme == "https" and any(parsed.path.startswith(prefix) for prefix in path_prefixes):
                selected.append(url)
        # Preserve sitemap order while removing duplicates.
        return list(dict.fromkeys(selected))

    def _filename(self, url: str) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", urlparse(url).path.rsplit("/", 1)[-1]).strip("-")[:80]
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return self.config.destination / f"{slug or 'document'}-{digest}.html"

    def _validate_html(self, path: Path) -> tuple[str, int]:
        facts = _HTMLFacts()
        facts.feed(path.read_text(encoding="utf-8", errors="replace"))
        text_length = len(" ".join(facts.text_parts))
        if text_length < self.config.min_text_characters:
            raise ValueError(f"正文过短（{text_length} 字符）")
        title = " ".join(facts.title_parts).strip()
        title = re.sub(r"\s*[|–—-]\s*NAIC\s*$", "", title, flags=re.IGNORECASE).strip()
        return title or path.stem, text_length

    def _download_one(self, url: str) -> dict[str, Any]:
        output = self._filename(url)
        partial = output.with_suffix(output.suffix + ".part")
        last_error = ""
        for attempt in range(1, self.config.max_retries + 2):
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            if offset:
                self.report["telemetry"]["resume_range_requests"] += 1
            self._throttle(url)
            try:
                with self.client.stream("GET", url, headers=headers) as response:
                    self.report["telemetry"]["requests"] += 1
                    if response.status_code == 429:
                        self.report["telemetry"]["http_429_count"] += 1
                    if response.status_code in RETRYABLE_STATUS and attempt <= self.config.max_retries:
                        last_error = f"HTTP {response.status_code}"
                        self._backoff(attempt, response.headers.get("retry-after"))
                        continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "html" not in content_type:
                        raise ValueError(f"非 HTML 响应：{content_type or 'unknown'}")
                    append = offset > 0 and response.status_code == 206
                    if offset and not append:
                        offset = 0
                    content_length = int(response.headers.get("content-length", "0") or 0)
                    expected = offset + content_length
                    if expected > self.config.max_file_bytes:
                        raise ValueError(f"单文件超过上限：{expected} bytes")
                    usage = allocated_bytes(self.config.budget_root)
                    if usage + content_length + self.config.reserve_bytes > self.config.max_allocated_bytes:
                        raise RuntimeError("磁盘预算不足：已为 SQLite 入库预留空间，停止采集")
                    mode = "ab" if append else "wb"
                    written = offset
                    with partial.open(mode) as handle:
                        for chunk in response.iter_bytes(64 * 1024):
                            written += len(chunk)
                            if written > self.config.max_file_bytes:
                                raise ValueError(f"单文件超过上限：{written} bytes")
                            if usage + written - offset + self.config.reserve_bytes > self.config.max_allocated_bytes:
                                raise RuntimeError("下载过程中触及磁盘预算，停止采集")
                            handle.write(chunk)
                partial.replace(output)
                title, text_characters = self._validate_html(output)
                payload = output.read_bytes()
                return {
                    "id": f"naic_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:20]}",
                    "title": title,
                    "publisher": "National Association of Insurance Commissioners (NAIC)",
                    "url": url,
                    "format": "html",
                    "local_path": str(output.resolve()),
                    "bytes": len(payload),
                    "text_characters": text_characters,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "downloaded_at": utc_now(),
                }
            except RuntimeError:
                raise
            except (httpx.HTTPError, OSError, ValueError) as exc:
                last_error = str(exc)
                if attempt > self.config.max_retries or isinstance(exc, ValueError):
                    break
                self._backoff(attempt)
        raise RuntimeError(last_error or "unknown download error")

    def collect(self, urls: list[str], *, source: dict[str, Any]) -> dict[str, Any]:
        self.report["source"] = source
        completed = {row["url"]: row for row in self.report["documents"]}
        checksums = {row["sha256"] for row in self.report["documents"]}
        # Validate persisted checkpoints before trusting them as resumed work.
        valid_documents = []
        for row in self.report["documents"]:
            path = Path(row["local_path"])
            if path.exists() and path.stat().st_size == row["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
                valid_documents.append(row)
        self.report["documents"] = valid_documents
        completed = {row["url"]: row for row in valid_documents}
        checksums = {row["sha256"] for row in valid_documents}
        self.report["telemetry"]["resumed_documents"] = len(valid_documents)
        self._checkpoint()

        for url in urls:
            if len(self.report["documents"]) >= self.config.target_count:
                break
            if url in completed:
                continue
            try:
                row = self._download_one(url)
                if row["sha256"] in checksums:
                    Path(row["local_path"]).unlink(missing_ok=True)
                    self.report["failures"].append({"url": url, "error": "duplicate_content", "at": utc_now()})
                    continue
                self.report["documents"].append(row)
                completed[url] = row
                checksums.add(row["sha256"])
            except RuntimeError as exc:
                self.report["failures"].append({"url": url, "error": str(exc), "at": utc_now()})
                if "磁盘预算" in str(exc):
                    self._checkpoint()
                    raise
            self._checkpoint()

        self.report["complete"] = len(self.report["documents"]) >= self.config.target_count
        self._checkpoint()
        if not self.report["complete"]:
            raise RuntimeError(f"候选源耗尽：仅采集 {len(self.report['documents'])}/{self.config.target_count} 份有效文档")
        return self.report


def ingest_collected_sources(
    service: RagForgeService,
    collection_report: dict[str, Any],
    *,
    report_path: str | Path,
    budget_root: str | Path,
    max_allocated_bytes: int,
) -> dict[str, Any]:
    """Resume-safe ingestion using stable document IDs from the source report."""

    output_path = Path(report_path)
    report = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {
        "schema_version": 1,
        "started_at": utc_now(),
        "imported": [],
        "failed": [],
    }
    imported_ids = {row["source_id"] for row in report["imported"]}
    for source in collection_report["documents"]:
        if source["id"] in imported_ids or service.repository.get_document(source["id"]):
            continue
        try:
            if allocated_bytes(budget_root) >= max_allocated_bytes:
                raise RuntimeError("SQLite 入库前已触及 2GB 数据目录预算")
            parsed = parse_path(source["local_path"])
            request = IngestDocumentRequest(
                title=source["title"],
                content=parsed.content,
                source_uri=source["url"],
                format=parsed.format,
                document_id=source["id"],
                metadata={
                    "publisher": source["publisher"],
                    "sha256": source["sha256"],
                    "downloaded_at": source["downloaded_at"],
                    "provenance": "public_web_source",
                    "license_note": "公开网页；再分发与生产使用前需核对发布方条款。",
                },
            )
            result = service._ingest_blocks(request, list(parsed.blocks))
            row = {"source_id": source["id"], **result.model_dump()}
            report["imported"].append(row)
            imported_ids.add(source["id"])
        except Exception as exc:  # every source remains auditable in the checkpoint
            report["failed"].append({"source_id": source["id"], "error": str(exc), "at": utc_now()})
        report.update({
            "updated_at": utc_now(),
            "requested": len(collection_report["documents"]),
            "imported_count": len(report["imported"]),
            "failed_count": len(report["failed"]),
            "allocated_bytes_under_budget_root": allocated_bytes(budget_root),
            "max_allocated_bytes": max_allocated_bytes,
        })
        _atomic_json(output_path, report)
    report["complete"] = len(imported_ids) == len(collection_report["documents"])
    report["database_stats"] = service.stats()
    report["updated_at"] = utc_now()
    _atomic_json(output_path, report)
    return report
