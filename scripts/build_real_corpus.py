#!/usr/bin/env python3
"""Build or audit the authoritative Chinese financial-insurance corpus."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ragforge.bulk import allocated_bytes
from ragforge.corpus import (
    download_official_sources,
    ingest_official_sources,
    load_authoritative_source_manifest,
    write_download_report,
)
from ragforge.service import RagForgeService


def write_summary(service: RagForgeService, output: Path, raw_root: Path, download_report: Path) -> dict[str, object]:
    documents = service.documents()
    formats = Counter(str(document.get("format", "unknown")) for document in documents)
    all_raw_files = [path for path in raw_root.rglob("*") if path.is_file()]
    report_documents: list[dict[str, object]] = []
    if download_report.is_file():
        report_documents = list(json.loads(download_report.read_text(encoding="utf-8")).get("documents", []))
    reported_paths = {Path(str(row["local_path"])).resolve() for row in report_documents if row.get("local_path")}
    raw_files = [path for path in all_raw_files if path.resolve() in reported_paths] if report_documents else all_raw_files
    summary: dict[str, object] = {
        "schema_version": 2,
        "generated_at": datetime.now(UTC).isoformat(),
        "measurement_kind": "real_local_files_and_sqlite",
        "database": str(service.repository.path.resolve()),
        "database_bytes": service.repository.path.stat().st_size if service.repository.path.exists() else 0,
        "corpus": service.stats(),
        "formats": dict(sorted(formats.items())),
        "raw_root": str(raw_root.resolve()),
        "raw_file_count": len(raw_files),
        "raw_file_bytes": sum(path.stat().st_size for path in raw_files),
        "allocated_bytes_under_raw_root": allocated_bytes(raw_root),
        "download_report_document_count": len(report_documents),
        "untracked_raw_file_count": len(all_raw_files) - len(raw_files),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _load_report_by_source_id(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["id"]): row
        for row in payload.get("documents", [])
        if isinstance(row, dict) and str(row.get("id", "")).strip()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/official_sources_expanded.json")
    parser.add_argument("--database", default="data/ragforge_financial_insurance_zh.db")
    parser.add_argument(
        "--raw-dir",
        default="data/motor_insurance/cn_motor_insurance",
        help="官方原始文件保存目录；车险语料默认直接落在 cn_motor_insurance 下。",
    )
    parser.add_argument("--download-report", default="data/processed/official_zh_download_report.json")
    parser.add_argument("--summary", default="data/processed/financial_insurance_zh_corpus_summary.json")
    parser.add_argument("--minimum-source-count", type=int, default=600)
    parser.add_argument("--enforce-source-target", action="store_true", help="少于目标数量时拒绝构建，防止把种子集包装为完整语料")
    parser.add_argument("--embedding", choices=["semantic", "hash"], default=os.environ.get("RAGFORGE_EMBEDDING", "semantic"))
    parser.add_argument("--reranker", choices=["cross-encoder", "lexical"], default=os.environ.get("RAGFORGE_RERANKER", "cross-encoder"))
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--batch-start", type=int, default=0, help="从清单的零基下标开始同步。")
    parser.add_argument("--batch-size", type=int, help="单次同步的来源数；省略时同步整个清单。")
    args = parser.parse_args()

    service = RagForgeService(args.database, embedding_backend=args.embedding, reranker_backend=args.reranker)
    manifest = load_authoritative_source_manifest(args.manifest)
    source_count = len(manifest["sources"])
    if args.batch_start < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("batch-start 不能为负数，batch-size 必须为正数")
    if args.enforce_source_target and source_count < args.minimum_source_count:
        parser.error(f"权威中文来源仅 {source_count} 份，未达到 {args.minimum_source_count} 份目标；请先人工审核并补充来源清单")
    if not args.summary_only:
        selected_sources = manifest["sources"][args.batch_start:]
        if args.batch_size is not None:
            selected_sources = selected_sources[:args.batch_size]
        if not selected_sources:
            parser.error("指定批次没有来源")
        batch_manifest_path = Path(args.manifest).with_suffix(".batch.json")
        batch_manifest_path.write_text(json.dumps({**manifest, "sources": selected_sources}, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            official_report = download_official_sources(batch_manifest_path, args.raw_dir)
        finally:
            batch_manifest_path.unlink(missing_ok=True)
        report_path = Path(args.download_report)
        merged_report = _load_report_by_source_id(report_path)
        merged_report.update({str(row["id"]): row for row in official_report})
        ordered_report = [merged_report[str(source["id"])] for source in manifest["sources"] if str(source["id"]) in merged_report]
        write_download_report(report_path, ordered_report)
        ingest_official_sources(service, official_report)
    summary = write_summary(service, Path(args.summary), Path(args.raw_dir), Path(args.download_report))
    summary["source_manifest"] = str(Path(args.manifest).resolve())
    summary["manifest_source_count"] = source_count
    summary["minimum_source_count"] = args.minimum_source_count
    summary["meets_source_target"] = source_count >= args.minimum_source_count
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
