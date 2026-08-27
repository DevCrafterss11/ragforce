#!/usr/bin/env python3
"""Rebuild a local corpus in bounded batches with a real embedding model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragforge.service import RagForgeService


EXTENSIONS = {".pdf", ".html", ".htm", ".doc", ".docx", ".pptx", ".xlsx", ".xls", ".srt", ".vtt", ".mp4", ".mov", ".mkv", ".avi", ".webm", ".mp3", ".m4a", ".wav", ".flac"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/motor_insurance/cn_motor_insurance")
    parser.add_argument("--database", required=True)
    parser.add_argument("--batch-start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    batch = paths[args.batch_start:args.batch_start + args.batch_size]
    if not batch:
        raise SystemExit("batch 为空")
    service = RagForgeService(args.database, embedding_backend="semantic", reranker_backend="lexical")
    imported, errors = [], []
    for path in batch:
        try:
            result = service.ingest_path(path, source_uri=str(path.relative_to(root)), title=path.stem, metadata={"local_path": str(path.relative_to(root)), "embedding_backend": "semantic"})
            imported.append({"path": str(path.relative_to(root)), "document_id": result.document_id, "chunk_count": result.chunk_count})
        except Exception as exc:
            errors.append({"path": str(path.relative_to(root)), "error": str(exc)})
    print(json.dumps({"batch_start": args.batch_start, "batch_size": len(batch), "imported": len(imported), "errors": errors, "stats": service.stats()}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
