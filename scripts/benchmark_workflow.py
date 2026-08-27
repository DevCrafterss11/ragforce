#!/usr/bin/env python3
"""Generate, review and export a human-verified retrieval benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragforge.benchmarking import (
    MOTOR_INSURANCE_CATEGORY_TARGETS,
    candidate_dataset_status,
    export_approved_benchmark,
    generate_candidate_dataset,
    load_candidate_dataset,
    review_candidate_dataset,
)
from ragforge.engines import OpenAICompatibleGenerator
from ragforge.repository import Repository


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGForge benchmark 人机协同工作流")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="从已入库中文证据生成待审核候选")
    generate.add_argument("--database", default="data/motor_insurance/ragforge_motor_insurance_main.db")
    generate.add_argument("--output", default="data/benchmark_work/motor_insurance_candidates.json")
    generate.add_argument("--dataset-name", default="cn_motor_insurance_authoritative_v1_candidates")
    generate.add_argument("--provenance", default="由 LLM 生成候选，仅人工批准项可导出为正式 benchmark。")
    generate.add_argument("--count", type=int, default=120)
    generate.add_argument("--unanswerable-ratio", type=float, default=10 / 120)
    generate.add_argument("--seed", type=int, default=42)

    review = subparsers.add_parser("review", help="逐条人工批准、修改或拒绝候选")
    review.add_argument("--input", default="data/benchmark_work/motor_insurance_candidates.json")
    review.add_argument("--reviewer", required=True)

    export = subparsers.add_parser("export", help="只导出已人工批准的正式 benchmark")
    export.add_argument("--input", default="data/benchmark_work/motor_insurance_candidates.json")
    export.add_argument("--output", default="data/motor_insurance/benchmark_v1.json")
    export.add_argument("--dataset-name")
    export.add_argument("--provenance")

    status = subparsers.add_parser("status", help="显示候选审核进度")
    status.add_argument("--input", default="data/benchmark_work/motor_insurance_candidates.json")

    args = parser.parse_args()
    if args.command == "generate":
        generator = OpenAICompatibleGenerator()
        if not generator.configured:
            parser.error("生成候选需要配置 LLM provider、API key 和 model")
        manifest = json.loads(Path("data/motor_insurance/cn_motor_insurance/manifest.json").read_text(encoding="utf-8"))
        # The local corpus manifest uses `documents`; normalize it to the
        # source fields needed for benchmark category selection.
        sources = manifest["documents"]
        primary_effective = {
            source["title"] for source in sources
            if source.get("evaluation_role", "primary") == "primary" and source.get("status", "effective") == "effective"
        }
        product_clauses = {
            source["title"] for source in sources
            if source.get("evaluation_role", "primary") == "primary"
            and source.get("status", "effective") == "effective"
            and source.get("source_class", "public_model_clause") in {"public_model_clause", "insurer_product_clause", "local_corpus_document"}
        }
        temporal_sources = primary_effective | {
            source["title"] for source in sources
            if source.get("insurance_type", "motor") != "cross_domain"
            and source.get("status", "effective") in {"draft", "historical", "effective"}
        }
        category_document_titles = {
            "coverage": primary_effective,
            "claim_process": primary_effective,
            "cross_source": primary_effective,
            "product_generalization": product_clauses,
            "temporal": temporal_sources,
            "unanswerable": primary_effective,
        }
        dataset = generate_candidate_dataset(
            Repository(args.database),
            generator,
            args.output,
            dataset_name=args.dataset_name,
            provenance=args.provenance,
            count=args.count,
            unanswerable_ratio=args.unanswerable_ratio,
            seed=args.seed,
            category_targets=MOTOR_INSURANCE_CATEGORY_TARGETS,
            category_document_titles=category_document_titles,
        )
        print(json.dumps({"output": args.output, "items": len(dataset.items)}, ensure_ascii=False, indent=2))
    elif args.command == "review":
        print(json.dumps(review_candidate_dataset(args.input, reviewer=args.reviewer), ensure_ascii=False, indent=2))
    elif args.command == "export":
        exported = export_approved_benchmark(
            args.input,
            args.output,
            dataset_name=args.dataset_name,
            provenance=args.provenance,
        )
        print(json.dumps({"output": args.output, "items": exported["item_count"]}, ensure_ascii=False, indent=2))
    else:
        dataset = load_candidate_dataset(args.input)
        print(json.dumps(candidate_dataset_status(dataset), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
