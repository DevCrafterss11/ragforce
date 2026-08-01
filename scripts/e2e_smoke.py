#!/usr/bin/env python3
"""Exercise the live API without touching an existing document."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx


def wait_for_job(client: httpx.Client, base_url: str, job_id: str) -> dict[str, object]:
    for _ in range(1200):
        response = client.get(f"{base_url}/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["status"] == "done":
            return job["result"]
        if job["status"] == "error":
            raise RuntimeError(str(job.get("message", "后台任务失败")))
        time.sleep(0.25)
    raise TimeoutError("后台任务超过 5 分钟未完成")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--keep", action="store_true", help="保留冒烟测试文档")
    parser.add_argument("--output", help="可选的 JSON 报告路径")
    args = parser.parse_args()
    base_url = args.url.rstrip("/")
    filename = f"ragforge_e2e_{uuid4().hex[:10]}.txt"
    content = "保险理赔申请应提交事故证明和费用单据，并保留原始材料。"
    report: dict[str, object] = {
        "measurement_kind": "real_http_end_to_end",
        "measured_at": datetime.now(UTC).isoformat(),
        "base_url": base_url,
    }
    document_id = None
    with httpx.Client(timeout=180, follow_redirects=True, trust_env=False) as client:
        health = client.get(f"{base_url}/health")
        health.raise_for_status()
        report["health"] = health.json()

        upload = client.post(f"{base_url}/documents/upload", files={"file": (filename, content.encode("utf-8"), "text/plain")})
        upload.raise_for_status()
        report["upload_status"] = upload.status_code
        result = wait_for_job(client, base_url, upload.json()["job_id"])
        document_id = str(result["document_id"])
        report["ingest"] = result

        answer = client.post(
            f"{base_url}/ask",
            json={"query": "保险理赔申请需要提交什么？", "top_k": 3, "candidate_k": 20, "strategy": "rrf", "rerank": False},
        )
        answer.raise_for_status()
        answer_body = answer.json()
        report["ask"] = {
            "grounded": answer_body["grounded"],
            "model": answer_body["model"],
            "evidence_count": len(answer_body["evidence"]),
            "latency_ms": answer_body["latency_ms"],
        }

        download = client.get(f"{base_url}/documents/{document_id}/download")
        download.raise_for_status()
        report["download_matches"] = download.content.decode("utf-8") == content

        reprocess = client.post(f"{base_url}/documents/{document_id}/reprocess")
        reprocess.raise_for_status()
        report["reprocess"] = wait_for_job(client, base_url, reprocess.json()["job_id"])

        if not args.keep:
            deletion = client.delete(f"{base_url}/documents/{document_id}")
            deletion.raise_for_status()
            report["delete_status"] = deletion.status_code
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
