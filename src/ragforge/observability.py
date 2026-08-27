"""Small, dependency-free observability helpers for the local service."""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict, deque
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import Lock
from typing import Any


request_id_context: ContextVar[str] = ContextVar("ragforge_request_id", default="-")


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_context.get()),
        }
        for name in ("event", "method", "route", "status_code", "latency_ms", "error_type"):
            value = getattr(record, name, None)
            if value is not None:
                payload[name] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("ragforge")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    level = os.environ.get("RAGFORGE_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    logger.propagate = False
    return logger


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


class MetricsRegistry:
    """Bounded in-memory HTTP metrics for local diagnostics and interviews."""

    def __init__(self, sample_limit: int = 1000) -> None:
        self._lock = Lock()
        self._request_counts: defaultdict[tuple[str, str, int], int] = defaultdict(int)
        self._latencies: defaultdict[tuple[str, str], deque[float]] = defaultdict(
            lambda: deque(maxlen=sample_limit)
        )

    def observe_http(self, method: str, route: str, status_code: int, latency_ms: float) -> None:
        key = (method, route)
        with self._lock:
            self._request_counts[(method, route, status_code)] += 1
            self._latencies[key].append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counts = dict(self._request_counts)
            latencies = {key: list(values) for key, values in self._latencies.items()}
        routes = []
        for (method, route), samples in sorted(latencies.items()):
            status_counts = {
                str(status): count
                for (count_method, count_route, status), count in sorted(counts.items())
                if count_method == method and count_route == route
            }
            routes.append({
                "method": method,
                "route": route,
                "request_count": sum(status_counts.values()),
                "status_counts": status_counts,
                "latency_ms": {
                    "sample_count": len(samples),
                    "avg": round(sum(samples) / len(samples), 3) if samples else 0.0,
                    "p50": round(_percentile(samples, 0.50), 3),
                    "p95": round(_percentile(samples, 0.95), 3),
                    "p99": round(_percentile(samples, 0.99), 3),
                },
            })
        return {
            "scope": "single_process",
            "generated_at": datetime.now(UTC).isoformat(),
            "request_count": sum(counts.values()),
            "routes": routes,
        }
