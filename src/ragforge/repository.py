"""SQLite repository. The schema maps directly to a future PostgreSQL migration."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, source_uri TEXT NOT NULL DEFAULT '',
    active_version_id TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS document_versions (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
    version_no INTEGER NOT NULL, checksum TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(document_id, version_no)
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES document_versions(id), ordinal INTEGER NOT NULL,
    page INTEGER, heading TEXT NOT NULL DEFAULT '', start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
    text TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}', vector_json TEXT NOT NULL,
    UNIQUE(version_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks(version_id, ordinal);
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY, dataset_name TEXT NOT NULL, config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL, latency_ms REAL NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS embedding_cache (
    embedding_model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (embedding_model, content_hash)
);
CREATE TABLE IF NOT EXISTS ingest_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK(status IN ('queued', 'processing', 'done', 'error')),
    message TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_ingest_jobs_status ON ingest_jobs(status, created_at);
"""


class Repository:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def ping(self) -> None:
        with self._connect() as connection:
            connection.execute("SELECT 1").fetchone()

    def create_document(self, *, document_id: str, title: str, source_uri: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO documents(id, title, source_uri) VALUES (?, ?, ?)",
                (document_id, title, source_uri),
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT d.*, v.version_no AS active_version_no, v.metadata_json, COUNT(c.id) AS chunk_count "
                "FROM documents d LEFT JOIN document_versions v ON d.active_version_id = v.id "
                "LEFT JOIN chunks c ON c.version_id = v.id GROUP BY d.id ORDER BY d.created_at DESC"
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            metadata = json.loads(item.pop("metadata_json") or "{}")
            item["format"] = metadata.get("format", "unknown")
            item["metadata"] = {key: value for key, value in metadata.items() if key != "stored_path"}
            result.append(item)
        return result

    def get_active_version(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT v.* FROM document_versions v JOIN documents d ON d.active_version_id = v.id WHERE d.id = ?",
                (document_id,),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        return item

    def get_document_versions(self, document_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM document_versions WHERE document_id = ? ORDER BY version_no DESC",
                (document_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            result.append(item)
        return result

    def delete_document(self, document_id: str) -> list[str]:
        versions = self.get_document_versions(document_id)
        stored_paths = [
            str(version["metadata"]["stored_path"])
            for version in versions
            if version["metadata"].get("stored_path")
        ]
        with self._connect() as connection:
            connection.execute("BEGIN")
            connection.execute(
                "DELETE FROM chunks WHERE version_id IN (SELECT id FROM document_versions WHERE document_id = ?)",
                (document_id,),
            )
            connection.execute("DELETE FROM document_versions WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            connection.commit()
        return stored_paths

    def stats(self) -> dict[str, Any]:
        with self._connect() as connection:
            document_count = int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            version_count = int(connection.execute("SELECT COUNT(*) FROM document_versions").fetchone()[0])
            active_chunk_count = int(connection.execute(
                "SELECT COUNT(*) FROM chunks c JOIN document_versions v ON c.version_id = v.id "
                "JOIN documents d ON v.document_id = d.id WHERE d.active_version_id = v.id"
            ).fetchone()[0])
            evaluation_count = int(connection.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0])
            latest = connection.execute(
                "SELECT dataset_name, config_json, metrics_json, latency_ms, created_at "
                "FROM evaluation_runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        latest_evaluation = None
        if latest:
            latest_evaluation = {
                "dataset_name": latest["dataset_name"],
                "config": json.loads(latest["config_json"]),
                "metrics": json.loads(latest["metrics_json"]),
                "latency_ms": latest["latency_ms"],
                "created_at": latest["created_at"],
            }
        return {
            "document_count": document_count,
            "version_count": version_count,
            "active_chunk_count": active_chunk_count,
            "evaluation_count": evaluation_count,
            "latest_evaluation": latest_evaluation,
        }

    def next_version_no(self, document_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(version_no), 0) AS current_version FROM document_versions WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return int(row["current_version"]) + 1

    def add_version(
        self,
        *,
        version_id: str,
        document_id: str,
        version_no: int,
        checksum: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN")
            connection.execute(
                "INSERT INTO document_versions(id, document_id, version_no, checksum, metadata_json) VALUES (?, ?, ?, ?, ?)",
                (version_id, document_id, version_no, checksum, json.dumps(metadata, ensure_ascii=False)),
            )
            connection.executemany(
                "INSERT INTO chunks(id, version_id, ordinal, page, heading, start_char, end_char, text, metadata_json, vector_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk["id"], version_id, chunk["ordinal"], chunk.get("page"), chunk["heading"],
                        chunk["start_char"], chunk["end_char"], chunk["text"],
                        json.dumps(chunk.get("metadata", {}), ensure_ascii=False),
                        json.dumps(chunk["vector"]),
                    )
                    for chunk in chunks
                ],
            )
            connection.execute("UPDATE documents SET active_version_id = ? WHERE id = ?", (version_id, document_id))
            connection.commit()

    def get_cached_embeddings(self, embedding_model: str, content_hashes: list[str]) -> dict[str, list[float]]:
        if not content_hashes:
            return {}
        unique_hashes = list(dict.fromkeys(content_hashes))
        placeholders = ",".join("?" for _ in unique_hashes)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT content_hash, vector_json FROM embedding_cache "
                f"WHERE embedding_model = ? AND content_hash IN ({placeholders})",
                (embedding_model, *unique_hashes),
            ).fetchall()
        return {str(row["content_hash"]): json.loads(row["vector_json"]) for row in rows}

    def store_cached_embeddings(self, embedding_model: str, vectors: dict[str, list[float]]) -> None:
        if not vectors:
            return
        with self._connect() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO embedding_cache(embedding_model, content_hash, vector_json) VALUES (?, ?, ?)",
                [
                    (embedding_model, content_hash, json.dumps(vector))
                    for content_hash, vector in vectors.items()
                ],
            )

    def active_chunks(self) -> list[dict[str, Any]]:
        query = """
            SELECT c.*, d.id AS document_id, d.title AS document_title, dv.version_no,
                   dv.metadata_json AS document_metadata_json
            FROM chunks c
            JOIN document_versions dv ON c.version_id = dv.id
            JOIN documents d ON dv.document_id = d.id
            WHERE d.active_version_id = dv.id
            ORDER BY d.created_at, c.ordinal
        """
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["vector"] = json.loads(item.pop("vector_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            item["document_metadata"] = json.loads(item.pop("document_metadata_json") or "{}")
            result.append(item)
        return result

    def record_evaluation(self, *, run_id: str, dataset_name: str, config: dict[str, Any], metrics: dict[str, Any], latency_ms: float) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO evaluation_runs(id, dataset_name, config_json, metrics_json, latency_ms) VALUES (?, ?, ?, ?, ?)",
                (run_id, dataset_name, json.dumps(config, ensure_ascii=False), json.dumps(metrics, ensure_ascii=False), latency_ms),
            )

    def list_evaluations(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, dataset_name, config_json, metrics_json, latency_ms, created_at "
                "FROM evaluation_runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "dataset_name": row["dataset_name"],
                "config": json.loads(row["config_json"]),
                "metrics": json.loads(row["metrics_json"]),
                "latency_ms": row["latency_ms"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def create_ingest_job(self, job_id: str, payload: dict[str, Any], message: str = "已进入解析队列") -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO ingest_jobs(id, status, message, payload_json) VALUES (?, 'queued', ?, ?)",
                (job_id, message, json.dumps(payload, ensure_ascii=False)),
            )

    def get_ingest_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM ingest_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
        raw_result = item.pop("result_json")
        item["result"] = json.loads(raw_result) if raw_result else None
        return item

    def claim_ingest_job(self, job_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE ingest_jobs SET status = 'processing', message = '正在解析、切分并生成向量', "
                "updated_at = CURRENT_TIMESTAMP WHERE id = ? AND status = 'queued'",
                (job_id,),
            )
        return cursor.rowcount == 1

    def finish_ingest_job(self, job_id: str, *, status: str, message: str, result: dict[str, Any] | None = None) -> None:
        if status not in {"done", "error"}:
            raise ValueError("任务结束状态仅支持 done 或 error")
        with self._connect() as connection:
            connection.execute(
                "UPDATE ingest_jobs SET status = ?, message = ?, result_json = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (status, message, json.dumps(result, ensure_ascii=False) if result is not None else None, job_id),
            )
            connection.execute(
                "DELETE FROM ingest_jobs WHERE id IN ("
                "SELECT id FROM ingest_jobs WHERE status IN ('done', 'error') "
                "ORDER BY updated_at DESC, rowid DESC LIMIT -1 OFFSET 500)"
            )

    def has_active_ingest_job(self, document_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM ingest_jobs WHERE status IN ('queued', 'processing') "
                "AND json_extract(payload_json, '$.document_id') = ? LIMIT 1",
                (document_id,),
            ).fetchone()
        return row is not None

    def requeue_interrupted_jobs(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE ingest_jobs SET status = 'queued', message = '服务重启，任务等待恢复', "
                "updated_at = CURRENT_TIMESTAMP WHERE status = 'processing'"
            )

    def queued_ingest_jobs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, payload_json FROM ingest_jobs WHERE status = 'queued' ORDER BY created_at, rowid"
            ).fetchall()
        return [{"id": row["id"], "payload": json.loads(row["payload_json"])} for row in rows]
