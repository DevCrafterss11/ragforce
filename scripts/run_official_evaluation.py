#!/usr/bin/env python3
"""Run the checked-in public insurance retrieval benchmark without synthetic scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragforge.corpus import evaluate_anchor_benchmark
from ragforge.service import RagForgeService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", default="data/motor_insurance/ragforge_motor_insurance_main.db")
    parser.add_argument("--benchmark", default="data/benchmarks/official_motor_claims_v2_bge.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args()
    service = RagForgeService(args.database)
    groups = []
    for strategy in ("bm25", "vector", "rrf"):
        for rerank in (False, True):
            report = evaluate_anchor_benchmark(
                service,
                args.benchmark,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                strategy=strategy,
                rerank=rerank,
            )
            groups.append({"strategy": strategy, "rerank": rerank, **report})
    output = {"measurement_kind": "real_local_execution", "benchmark": args.benchmark, "groups": groups}
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
