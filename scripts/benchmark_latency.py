#!/usr/bin/env python3
"""Measure real HTTP wall-clock latency for the RAGForge search endpoint."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--query", default="发生保险事故后如何申请理赔？")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--strategy", choices=["bm25", "vector", "score", "rrf"], default="rrf")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    payload = {"query": args.query, "top_k": 3, "candidate_k": 100, "strategy": args.strategy, "rerank": args.rerank}

    def request_once() -> dict[str, object]:
        started = time.perf_counter_ns()
        try:
            response = httpx.post(f"{args.url.rstrip('/')}/search", json=payload, timeout=180, trust_env=False)
            response.raise_for_status()
            return {"ok": True, "status": response.status_code, "latency_ms": (time.perf_counter_ns() - started) / 1_000_000}
        except Exception as exc:
            return {"ok": False, "error": type(exc).__name__, "latency_ms": (time.perf_counter_ns() - started) / 1_000_000}

    for _ in range(args.warmup):
        request_once()
    wall_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        samples = list(executor.map(lambda _: request_once(), range(args.requests)))
    wall_seconds = time.perf_counter() - wall_started
    successful = [float(sample["latency_ms"]) for sample in samples if sample["ok"]]
    if not successful:
        raise SystemExit("所有请求均失败")
    report = {
        "measurement_kind": "real_http_wall_clock",
        "config": vars(args),
        "success_count": len(successful),
        "error_count": len(samples) - len(successful),
        "avg_ms": statistics.fmean(successful),
        "p50_ms": percentile(successful, 0.50),
        "p95_ms": percentile(successful, 0.95),
        "p99_ms": percentile(successful, 0.99),
        "throughput_requests_per_second": len(successful) / wall_seconds,
        "first_five_samples": samples[:5],
        "slowest_five_samples": sorted(samples, key=lambda row: float(row["latency_ms"]), reverse=True)[:5],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
