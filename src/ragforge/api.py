"""FastAPI surface for the RAGForge MVP."""

from __future__ import annotations

import os
import json
import hashlib
import shutil
import zipfile
import re
import time
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from ragforge.engines import LLMUpstreamError
from ragforge.models import BenchmarkRequest, IngestDocumentRequest, SearchRequest
from ragforge.observability import MetricsRegistry, configure_logging, request_id_context
from ragforge.service import RagForgeService


def _database_path() -> Path:
    raw = os.environ.get("RAGFORGE_DB", "data/motor_insurance/ragforge_motor_insurance_main.db")
    return Path(raw).resolve()


@asynccontextmanager
async def lifespan(application: FastAPI):
    del application
    service.repository.requeue_interrupted_jobs()
    for job in service.repository.queued_ingest_jobs():
        _submit_ingest_job(str(job["id"]), dict(job["payload"]))
    yield


app = FastAPI(
    title="RAGForge",
    version="0.1.0",
    description="Evidence-grounded RAG retrieval and evaluation MVP",
    lifespan=lifespan,
)
logger = configure_logging()
metrics_registry = MetricsRegistry()
cors_origins = [
    origin.strip()
    for origin in os.environ.get(
        "RAGFORGE_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001,https://ragforge-evidence-showcase.ljljljk123.chatgpt.site",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observe_http_request(request: Request, call_next):
    request_id = uuid4().hex
    token = request_id_context.set(request_id)
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as exc:
        route = getattr(request.scope.get("route"), "path", "__unmatched__")
        logger.exception(
            "http_request_failed",
            extra={"event": "http_request", "method": request.method, "route": route, "error_type": type(exc).__name__},
        )
        raise
    finally:
        latency_ms = (time.perf_counter() - started) * 1000
        route = getattr(request.scope.get("route"), "path", "__unmatched__")
        metrics_registry.observe_http(request.method, route, status_code, latency_ms)
        logger.info(
            "http_request_completed",
            extra={
                "event": "http_request",
                "method": request.method,
                "route": route,
                "status_code": status_code,
                "latency_ms": round(latency_ms, 3),
            },
        )
        request_id_context.reset(token)
service = RagForgeService(_database_path())
ingest_executor = ThreadPoolExecutor(
    max_workers=max(1, min(4, int(os.environ.get("RAGFORGE_INGEST_WORKERS", "2")))),
    thread_name_prefix="ragforge-ingest",
)
ask_slots = BoundedSemaphore(max(1, int(os.environ.get("RAGFORGE_MAX_CONCURRENT_ASK", "2"))))

SUPPORTED_UPLOADS = {
    ".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm", ".pdf", ".docx", ".pptx",
    ".xlsx", ".xlsm", ".xls", ".srt", ".vtt", ".mp4", ".mov", ".mkv", ".avi", ".webm", ".mp3", ".m4a",
    ".wav", ".flac",
}


def _upload_root() -> Path:
    root = Path(os.environ.get("RAGFORGE_UPLOAD_DIR", "data/uploads")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _valid_document_id(document_id: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_-]{1,80}", document_id) is not None


def _validate_uploaded_file(path: Path, suffix: str) -> None:
    if path.stat().st_size == 0:
        raise ValueError("上传文件为空")
    header = path.read_bytes()[:8]
    if suffix == ".pdf" and not header.startswith(b"%PDF-"):
        raise ValueError("文件扩展名为 PDF，但内容不是有效 PDF")
    if suffix in {".docx", ".pptx", ".xlsx", ".xlsm"} and not zipfile.is_zipfile(path):
        raise ValueError("Office 文件内容与扩展名不匹配")
    if suffix == ".xls" and not header.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise ValueError("XLS 文件内容与扩展名不匹配")


def _run_ingest_job(
    job_id: str,
    path: Path,
    *,
    document_id: str,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
    enable_ocr: bool,
    pdf_parser: str,
    raw_sha256: str,
    force: bool = False,
) -> None:
    if not service.repository.claim_ingest_job(job_id):
        return
    try:
        result = service.ingest_path(
            path,
            document_id=document_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            enable_ocr=enable_ocr,
            pdf_parser=pdf_parser,
            source_uri=f"upload://{filename}",
            title=Path(filename).stem,
            metadata={"stored_path": str(path), "original_filename": filename, "raw_sha256": raw_sha256},
            force=force,
        )
        if result.deduplicated:
            active = service.repository.get_active_version(document_id)
            active_path = str(active["metadata"].get("stored_path", "")) if active else ""
            if str(path) != active_path:
                path.unlink(missing_ok=True)
        service.repository.finish_ingest_job(job_id, status="done", message="解析入库完成", result=result.model_dump())
    except Exception as exc:
        if not force:
            path.unlink(missing_ok=True)
        service.repository.finish_ingest_job(job_id, status="error", message=str(exc) or type(exc).__name__)


def _submit_ingest_job(job_id: str, payload: dict[str, object]) -> None:
    ingest_executor.submit(
        _run_ingest_job,
        job_id,
        Path(str(payload["path"])),
        document_id=str(payload["document_id"]),
        filename=str(payload["filename"]),
        chunk_size=int(payload["chunk_size"]),
        chunk_overlap=int(payload["chunk_overlap"]),
        enable_ocr=bool(payload["enable_ocr"]),
        pdf_parser=str(payload["pdf_parser"]),
        raw_sha256=str(payload["raw_sha256"]),
        force=bool(payload.get("force", False)),
    )


def _ocr_available() -> bool:
    if not all(find_spec(package) is not None for package in ("paddleocr", "paddle", "paddlex", "fitz")):
        return False
    try:
        from paddlex.utils.deps import is_extra_available  # type: ignore[import-not-found]

        return bool(is_extra_available("ocr"))
    except (ImportError, KeyError):
        return False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, object]:
    try:
        service.repository.ping()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库未就绪") from exc
    return {
        "status": "ready",
        "database": "ok",
        "llm_configured": service.generator.configured,
    }


@app.get("/metrics")
def metrics() -> dict[str, object]:
    return metrics_registry.snapshot()


@app.get("/documents")
def documents() -> list[dict[str, object]]:
    return service.documents()


@app.get("/stats")
def stats() -> dict[str, object]:
    return service.stats()


@app.get("/capabilities")
def capabilities() -> dict[str, object]:
    return {
        "ocr_available": _ocr_available(),
        "deepdoc_available": find_spec("deepdoc") is not None,
        "media_available": find_spec("faster_whisper") is not None,
        "llm_configured": service.generator.configured,
        "llm_model": service.generator.model if service.generator.configured else None,
        "supported_formats": sorted(suffix.lstrip(".") for suffix in SUPPORTED_UPLOADS),
    }


@app.post("/documents")
def ingest(request: IngestDocumentRequest):
    return service.ingest(request)


@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    document_id: str | None = Form(default=None),
    enable_ocr: bool = Form(default=False),
    pdf_parser: str = Form(default="native"),
    chunk_size: int = Form(default=500),
    chunk_overlap: int = Form(default=80),
):
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOADS:
        raise HTTPException(status_code=415, detail=f"不支持的文件类型：{suffix or '无扩展名'}")
    if pdf_parser not in {"native", "deepdoc"}:
        raise HTTPException(status_code=400, detail="pdf_parser 仅支持 native 或 deepdoc")
    if not 120 <= chunk_size <= 3000 or not 0 <= chunk_overlap <= min(500, chunk_size - 1):
        raise HTTPException(status_code=400, detail="切分参数无效：chunk_size 需为 120–3000，overlap 必须小于 chunk_size 且不超过 500")
    max_bytes = int(os.environ.get("RAGFORGE_MAX_UPLOAD_MB", "100")) * 1024 * 1024
    if document_id and not _valid_document_id(document_id):
        raise HTTPException(status_code=400, detail="document_id 仅允许字母、数字、下划线和连字符")
    stable_id = document_id or f"doc_upload_{hashlib.sha256(filename.lower().encode('utf-8')).hexdigest()[:16]}"
    if service.repository.has_active_ingest_job(stable_id):
        raise HTTPException(status_code=409, detail="该文档已有解析任务正在进行")
    target_dir = _upload_root() / stable_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{uuid4().hex}{suffix}"
    try:
        size = 0
        digest = hashlib.sha256()
        with target.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="文件超过服务端上传大小限制")
                digest.update(chunk)
                destination.write(chunk)
        _validate_uploaded_file(target, suffix)
        job_id = f"job_{uuid4().hex[:16]}"
        payload: dict[str, object] = {
            "path": str(target),
            "document_id": stable_id,
            "filename": filename,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "enable_ocr": enable_ocr,
            "pdf_parser": pdf_parser,
            "raw_sha256": digest.hexdigest(),
            "force": False,
        }
        service.repository.create_ingest_job(job_id, payload)
        _submit_ingest_job(job_id, payload)
        return Response(
            content=json.dumps({"job_id": job_id, "status": "queued", "filename": filename, "bytes": size, "format": suffix.lstrip(".")}),
            status_code=status.HTTP_202_ACCEPTED,
            media_type="application/json",
        )
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = service.repository.get_ingest_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {key: job[key] for key in ("id", "status", "message", "result", "created_at", "updated_at")}


@app.get("/documents/{document_id}/download")
def download_document(document_id: str, inline: bool = False):
    if not _valid_document_id(document_id):
        raise HTTPException(status_code=400, detail="document_id 格式无效")
    version = service.repository.get_active_version(document_id)
    document = service.repository.get_document(document_id)
    if not version or not version["metadata"].get("stored_path"):
        source_uri = str(document.get("source_uri", "")) if document else ""
        if source_uri.startswith(("https://", "http://")):
            return RedirectResponse(source_uri, status_code=307)
        raise HTTPException(status_code=404, detail="该文档没有可下载的本地原件")
    path = Path(str(version["metadata"]["stored_path"]))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="原件文件已丢失")
    return FileResponse(
        path,
        filename=str(version["metadata"].get("original_filename") or path.name),
        content_disposition_type="inline" if inline else "attachment",
    )


@app.post("/documents/{document_id}/reprocess", status_code=202)
def reprocess_document(document_id: str, enable_ocr: bool = False, pdf_parser: str = "native"):
    if not _valid_document_id(document_id):
        raise HTTPException(status_code=400, detail="document_id 格式无效")
    if pdf_parser not in {"native", "deepdoc"}:
        raise HTTPException(status_code=400, detail="pdf_parser 仅支持 native 或 deepdoc")
    if service.repository.has_active_ingest_job(document_id):
        raise HTTPException(status_code=409, detail="该文档已有解析任务正在进行")
    version = service.repository.get_active_version(document_id)
    if not version or not version["metadata"].get("stored_path"):
        raise HTTPException(status_code=404, detail="该文档没有可重新解析的本地原件")
    path = Path(str(version["metadata"]["stored_path"]))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="原件文件已丢失")
    filename = str(version["metadata"].get("original_filename") or path.name)
    job_id = f"job_{uuid4().hex[:16]}"
    payload = {
        "path": str(path),
        "document_id": document_id,
        "filename": filename,
        "chunk_size": 500,
        "chunk_overlap": 80,
        "enable_ocr": enable_ocr,
        "pdf_parser": pdf_parser,
        "raw_sha256": str(version["metadata"].get("raw_sha256") or version["checksum"]),
        "force": True,
    }
    service.repository.create_ingest_job(job_id, payload, message="已进入重新解析队列")
    _submit_ingest_job(job_id, payload)
    return {"job_id": job_id, "status": "queued"}


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str):
    if not _valid_document_id(document_id):
        raise HTTPException(status_code=400, detail="document_id 格式无效")
    if service.repository.has_active_ingest_job(document_id):
        raise HTTPException(status_code=409, detail="文档正在解析，暂时不能删除")
    try:
        stored_paths = service.delete_document(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    root = _upload_root()
    for value in stored_paths:
        path = Path(value).resolve()
        if path.is_relative_to(root) and path.is_file():
            path.unlink()
    document_dir = (root / document_id).resolve()
    if document_dir.parent == root and document_dir.is_dir():
        shutil.rmtree(document_dir)
    return Response(status_code=204)


@app.post("/search")
def search(request: SearchRequest):
    return service.search(request)


@app.post("/ask")
def ask(request: SearchRequest):
    if not ask_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="问答服务繁忙，请稍后重试")
    try:
        return service.ask(request)
    except LLMUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        # Never expose upstream credentials or raw provider responses to the browser.
        if exc.__class__.__module__.startswith(("httpx", "httpcore")):
            raise HTTPException(status_code=502, detail=f"LLM 上游请求失败：{type(exc).__name__}") from exc
        raise
    finally:
        ask_slots.release()


@app.post("/benchmarks/evaluate")
def evaluate(request: BenchmarkRequest):
    try:
        return service.evaluate(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/evaluations")
def evaluations(limit: int = 20):
    return service.repository.list_evaluations(max(1, min(limit, 100)))
