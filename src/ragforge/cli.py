"""Small CLI for local, repeatable document ingestion."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ragforge.corpus import (
    download_official_sources,
    evaluate_anchor_benchmark,
    ingest_official_sources,
    write_download_report,
)
from ragforge.service import RagForgeService


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGForge local ingestion CLI")
    parser.add_argument("path", nargs="?", help="path to a supported document, subtitle, audio, or video file")
    parser.add_argument("--database", default=os.environ.get("RAGFORGE_DB", "data/motor_insurance/ragforge_motor_insurance_main.db"))
    parser.add_argument("--document-id", default=None)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--enable-ocr", action="store_true", help="对扫描型 PDF 页启用 PaddleOCR")
    parser.add_argument("--pdf-parser", choices=["native", "deepdoc"], default="native", help="PDF 解析后端；DeepDoc 需另行安装 RAGFlow 运行时")
    parser.add_argument("--workers", type=int, default=4, help="目录导入时的并发解析线程数")
    parser.add_argument("--embedding", choices=["semantic", "hash"], default=os.environ.get("RAGFORGE_EMBEDDING", "semantic"))
    parser.add_argument("--reranker", choices=["cross-encoder", "lexical"], default=os.environ.get("RAGFORGE_RERANKER", "cross-encoder"))
    parser.add_argument(
        "--download-authoritative-zh-corpus",
        "--download-official-corpus",
        dest="download_authoritative_zh_corpus",
        action="store_true",
        help="下载来源清单中的中文权威保险材料，并写入 URL、发布日期、下载时间和 SHA-256 报告",
    )
    parser.add_argument("--evaluate-official-benchmark", action="store_true", help="对已导入公开保险材料运行人工锚点基准")
    args = parser.parse_args()
    service = RagForgeService(Path(args.database), embedding_backend=args.embedding, reranker_backend=args.reranker)
    if args.download_authoritative_zh_corpus:
        report = download_official_sources("data/official_sources_expanded.json", "data/raw/financial_insurance_zh")
        write_download_report("data/processed/official_zh_download_report.json", report)
        print(json.dumps(ingest_official_sources(service, report), ensure_ascii=False, indent=2))
        return
    if args.evaluate_official_benchmark:
        print(evaluate_anchor_benchmark(service, "data/benchmarks/official_motor_claims.json", rerank=args.reranker == "cross-encoder"))
        return
    if not args.path:
        parser.error("需要提供文档路径，或使用 --download-authoritative-zh-corpus / --evaluate-official-benchmark")
    input_path = Path(args.path)
    if input_path.is_dir():
        supported = {
            ".txt", ".md", ".markdown", ".csv", ".json", ".srt", ".vtt", ".html", ".htm",
            ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".xls", ".mp4", ".mov", ".mkv", ".avi",
            ".webm", ".mp3", ".m4a", ".wav", ".flac",
        }
        report = service.ingest_paths(
            [path for path in input_path.rglob("*") if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in supported],
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            enable_ocr=args.enable_ocr,
            pdf_parser=args.pdf_parser,
            workers=args.workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    result = service.ingest_path(
        args.path,
        document_id=args.document_id,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        enable_ocr=args.enable_ocr,
        pdf_parser=args.pdf_parser,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
