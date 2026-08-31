#!/usr/bin/env python3
"""Run retrieval infrastructure experiments against a reviewed benchmark."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from ragforge.corpus import evaluate_anchor_benchmark
from ragforge.service import RagForgeService


def _csv_ints(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("需要至少一个整数")
    return values


def _csv_strings(raw: str) -> list[str]:
    values = [value.strip() for value in raw.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("需要至少一个值")
    return values


def _run_group(
    *,
    service: RagForgeService,
    benchmark: str,
    top_k: int,
    candidate_k: int,
    strategy: str,
    rerank: bool,
    vector_index: str,
    hnsw_ef_search: int | None,
    bge_instruction_mode: str,
) -> dict[str, Any]:
    previous_index = os.environ.get("RAGFORGE_VECTOR_INDEX")
    previous_ef = os.environ.get("RAGFORGE_HNSW_EF_SEARCH")
    os.environ["RAGFORGE_VECTOR_INDEX"] = vector_index
    if hnsw_ef_search is not None:
        os.environ["RAGFORGE_HNSW_EF_SEARCH"] = str(hnsw_ef_search)
    try:
        service._invalidate_corpus_cache()
        started = time.perf_counter()
        report = evaluate_anchor_benchmark(
            service,
            benchmark,
            top_k=top_k,
            candidate_k=candidate_k,
            strategy=strategy,
            rerank=rerank,
        )
        wall_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "strategy": strategy,
            "rerank": rerank,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "vector_index": vector_index,
            "hnsw_ef_search": hnsw_ef_search,
            "bge_instruction_mode": bge_instruction_mode,
            "embedding_model": service.embedding.name,
            "reranker_model": service.reranker.name,
            "wall_ms": wall_ms,
            **report,
        }
    finally:
        if previous_index is None:
            os.environ.pop("RAGFORGE_VECTOR_INDEX", None)
        else:
            os.environ["RAGFORGE_VECTOR_INDEX"] = previous_index
        if previous_ef is None:
            os.environ.pop("RAGFORGE_HNSW_EF_SEARCH", None)
        else:
            os.environ["RAGFORGE_HNSW_EF_SEARCH"] = previous_ef
        service._invalidate_corpus_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGForge retrieval experiment matrix")
    parser.add_argument("--database", default="data/motor_insurance/ragforge_motor_insurance_main.db")
    parser.add_argument("--benchmark", default="data/benchmarks/official_motor_claims_v2_bge.json")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=_csv_ints, default=[10, 20, 30, 50, 100])
    parser.add_argument("--strategies", type=_csv_strings, default=["bm25", "vector", "rrf"])
    parser.add_argument("--rerank-modes", choices=["both", "true", "false"], default="both")
    parser.add_argument("--vector-indexes", type=_csv_strings, default=["brute_force"])
    parser.add_argument("--hnsw-ef-search", type=_csv_ints, default=[16, 32, 64, 128])
    parser.add_argument(
        "--bge-instruction-modes",
        type=_csv_strings,
        default=[os.environ.get("RAGFORGE_BGE_INSTRUCTION_MODE", "query_only")],
        help="BGE 指令模式矩阵：query_only,both,none；仅 semantic embedding 生效",
    )
    parser.add_argument("--embedding", choices=["semantic", "hash"], default=os.environ.get("RAGFORGE_EMBEDDING", "semantic"))
    parser.add_argument("--reranker", choices=["cross-encoder", "lexical"], default=os.environ.get("RAGFORGE_RERANKER", "cross-encoder"))
    parser.add_argument("--output")
    args = parser.parse_args()

    rerank_values = [False, True] if args.rerank_modes == "both" else [args.rerank_modes == "true"]
    groups = []
    previous_instruction_mode = os.environ.get("RAGFORGE_BGE_INSTRUCTION_MODE")
    try:
        for instruction_mode in args.bge_instruction_modes:
            os.environ["RAGFORGE_BGE_INSTRUCTION_MODE"] = instruction_mode
            # The embedding adapter reads this setting during construction, so each
            # instruction mode needs a fresh service and corpus cache.
            service = RagForgeService(args.database, embedding_backend=args.embedding, reranker_backend=args.reranker)
            for vector_index in args.vector_indexes:
                ef_values = args.hnsw_ef_search if vector_index in {"hnsw", "hnswlib", "ann"} else [None]
                for ef_search in ef_values:
                    for candidate_k in args.candidate_k:
                        for strategy in args.strategies:
                            for rerank in rerank_values:
                                groups.append(_run_group(
                                    service=service,
                                    benchmark=args.benchmark,
                                    top_k=args.top_k,
                                    candidate_k=candidate_k,
                                    strategy=strategy,
                                    rerank=rerank,
                                    vector_index=vector_index,
                                    hnsw_ef_search=ef_search,
                                    bge_instruction_mode=instruction_mode,
                                ))
    finally:
        if previous_instruction_mode is None:
            os.environ.pop("RAGFORGE_BGE_INSTRUCTION_MODE", None)
        else:
            os.environ["RAGFORGE_BGE_INSTRUCTION_MODE"] = previous_instruction_mode
    output = {
        "measurement_kind": "retrieval_experiment_matrix",
        "database": args.database,
        "benchmark": args.benchmark,
        "embedding_backend": args.embedding,
        "reranker_backend": args.reranker,
        "bge_instruction_modes": args.bge_instruction_modes,
        "groups": groups,
    }
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
