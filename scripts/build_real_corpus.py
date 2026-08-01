#!/usr/bin/env python3
"""Build or audit the real public-insurance corpus with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ragforge.bulk import CollectionConfig, ResumableCollector, allocated_bytes, ingest_collected_sources
from ragforge.corpus import download_official_sources, ingest_official_sources
from ragforge.service import RagForgeService


def write_summary(service: RagForgeService, output: Path, data_root: Path) -> dict[str, object]:
    documents = service.documents()
    formats = Counter(str(document.get("format", "unknown")) for document in documents)
    raw_files = [path for path in (data_root / "raw").rglob("*") if path.is_file()]
    summary: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "measurement_kind": "real_local_files_and_sqlite",
        "database": str(service.repository.path.resolve()),
        "database_bytes": service.repository.path.stat().st_size if service.repository.path.exists() else 0,
        "corpus": service.stats(),
        "formats": dict(sorted(formats.items())),
        "raw_file_count": len(raw_files),
        "raw_file_bytes": sum(path.stat().st_size for path in raw_files),
        "allocated_bytes_under_data_root": allocated_bytes(data_root),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--database", default="data/ragforge_official_500.db")
    parser.add_argument("--max-disk-gb", type=float, default=2.0)
    parser.add_argument("--reserve-mb", type=int, default=256)
    parser.add_argument("--per-domain-seconds", type=float, default=0.20)
    parser.add_argument("--sitemap", default="https://content.naic.org/sitemap.xml")
    parser.add_argument("--summary", default="data/processed/real_corpus_summary.json")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    data_root = Path("data")
    service = RagForgeService(args.database)
    if not args.summary_only:
        official_report = download_official_sources("data/official_sources.json", data_root / "raw" / "official_insurance")
        ingest_official_sources(service, official_report)
        remaining = max(0, args.target - len(official_report))
        if remaining:
            collection_report_path = data_root / "processed" / "naic_collection_report.json"
            collector = ResumableCollector(CollectionConfig(
                destination=data_root / "raw" / "naic_articles",
                report_path=collection_report_path,
                budget_root=data_root,
                target_count=remaining,
                max_allocated_bytes=int(args.max_disk_gb * 1024**3),
                reserve_bytes=args.reserve_mb * 1024**2,
                per_domain_interval_seconds=args.per_domain_seconds,
            ))
            try:
                urls = collector.discover(args.sitemap, path_prefixes=("/article/",))
                collection = collector.collect(urls, source={"publisher": "NAIC", "sitemap": args.sitemap})
            finally:
                collector.close()
            ingest_collected_sources(
                service,
                collection,
                report_path=data_root / "processed" / "naic_ingestion_report.json",
                budget_root=data_root,
                max_allocated_bytes=int(args.max_disk_gb * 1024**3),
            )
    summary = write_summary(service, Path(args.summary), data_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
