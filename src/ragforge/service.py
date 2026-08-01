"""Application service for ingestion, evidence retrieval, grounded answers, and evaluation."""

from __future__ import annotations

import hashlib
import math
import re
import time
from threading import RLock
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

from ragforge.chunking import chunk_text
from ragforge.engines import OpenAICompatibleGenerator, build_embedding, build_reranker
from ragforge.models import (
    AskResponse,
    BenchmarkRequest,
    BenchmarkResponse,
    CitationAnchor,
    DocumentVersionResponse,
    Evidence,
    IngestDocumentRequest,
    SearchRequest,
    SearchResponse,
)
from ragforge.parsers import ParsedBlock, parse_path
from ragforge.repository import Repository
from ragforge.retrieval import BM25, minmax, rrf


class RagForgeService:
    def __init__(
        self,
        database_path: str | Path,
        *,
        embedding_backend: str | None = None,
        reranker_backend: str | None = None,
    ) -> None:
        self.repository = Repository(database_path)
        self.embedding = build_embedding(embedding_backend)
        self.reranker = build_reranker(reranker_backend)
        self.generator = OpenAICompatibleGenerator()
        self._corpus_cache: tuple[list[dict[str, object]], list[str], BM25] | None = None
        self._corpus_lock = RLock()
        self._ingest_lock = RLock()

    def _invalidate_corpus_cache(self) -> None:
        with self._corpus_lock:
            self._corpus_cache = None

    def _active_corpus(self) -> tuple[list[dict[str, object]], list[str], BM25]:
        with self._corpus_lock:
            if self._corpus_cache is None:
                chunks = self.repository.active_chunks()
                texts = [str(chunk["text"]) for chunk in chunks]
                self._corpus_cache = (chunks, texts, BM25(texts))
            return self._corpus_cache

    def ingest(self, request: IngestDocumentRequest) -> DocumentVersionResponse:
        return self._ingest_blocks(request, [ParsedBlock(request.content)])

    def _ingest_blocks(self, request: IngestDocumentRequest, blocks: list[ParsedBlock]) -> DocumentVersionResponse:
        document_id = request.document_id or f"doc_{uuid4().hex[:12]}"
        document = self.repository.get_document(document_id)
        if document is None:
            self.repository.create_document(document_id=document_id, title=request.title, source_uri=request.source_uri)
        version_no = self.repository.next_version_no(document_id)
        version_id = f"ver_{uuid4().hex[:12]}"
        drafts = []
        ordinal = 0
        for block in blocks:
            for draft in chunk_text(block.text, chunk_size=request.chunk_size, overlap=request.chunk_overlap):
                drafts.append((ordinal, draft, block))
                ordinal += 1
        draft_texts = [draft.text for _, draft, _ in drafts]
        vectors = self.embedding.encode_many(draft_texts)
        chunks = [
            {
                "id": f"chk_{uuid4().hex[:16]}",
                "ordinal": ordinal,
                "page": block.page,
                "heading": draft.heading,
                "start_char": draft.start_char,
                "end_char": draft.end_char,
                "text": draft.text,
                "metadata": {"format": request.format, "embedding_model": self.embedding.name, **block.metadata},
                "vector": vector,
            }
            for (ordinal, draft, block), vector in zip(drafts, vectors, strict=True)
        ]
        checksum = str(request.metadata.get("raw_sha256") or hashlib.sha256(request.content.encode("utf-8")).hexdigest())
        self.repository.add_version(
            version_id=version_id,
            document_id=document_id,
            version_no=version_no,
            checksum=checksum,
            metadata={**request.metadata, "format": request.format, "source_uri": request.source_uri, "embedding_model": self.embedding.name},
            chunks=chunks,
        )
        self._invalidate_corpus_cache()
        return DocumentVersionResponse(
            document_id=document_id,
            version_id=version_id,
            version_no=version_no,
            chunk_count=len(chunks),
        )

    def ingest_path(
        self,
        path: str | Path,
        *,
        document_id: str | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        enable_ocr: bool = False,
        pdf_parser: str = "native",
        source_uri: str | None = None,
        title: str | None = None,
        metadata: dict[str, object] | None = None,
        force: bool = False,
    ) -> DocumentVersionResponse:
        source = Path(path)
        details = dict(metadata or {})
        raw_sha256 = str(details.get("raw_sha256") or hashlib.sha256(source.read_bytes()).hexdigest())
        details["raw_sha256"] = raw_sha256
        with self._ingest_lock:
            if document_id and not force:
                current = self.repository.get_active_version(document_id)
                if current and current["metadata"].get("raw_sha256") == raw_sha256:
                    chunk_count = sum(1 for chunk in self.repository.active_chunks() if chunk["document_id"] == document_id)
                    return DocumentVersionResponse(
                        document_id=document_id,
                        version_id=str(current["id"]),
                        version_no=int(current["version_no"]),
                        chunk_count=chunk_count,
                        deduplicated=True,
                    )
            parsed = parse_path(source, enable_ocr=enable_ocr, parser_backend=pdf_parser)
            request = IngestDocumentRequest(
                title=title or parsed.title,
                content=parsed.content,
                source_uri=source_uri or str(source.resolve()),
                format=parsed.format,
                document_id=document_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                metadata=details,
            )
            return self._ingest_blocks(request, list(parsed.blocks) or [ParsedBlock(parsed.content)])

    def delete_document(self, document_id: str) -> list[str]:
        if self.repository.get_document(document_id) is None:
            raise ValueError("文档不存在")
        stored_paths = self.repository.delete_document(document_id)
        self._invalidate_corpus_cache()
        return stored_paths

    def ingest_paths(
        self,
        paths: list[str | Path],
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        enable_ocr: bool = False,
        pdf_parser: str = "native",
        workers: int = 4,
    ) -> dict[str, object]:
        """Parse a document batch concurrently, then persist versions deterministically.

        Parsing is generally I/O bound and independent per file, while database
        writes and embedding creation remain serialized to keep SQLite version
        updates safe and reproducible.  Individual failures are returned in
        the report and never silently skipped.
        """

        if workers < 1 or workers > 32:
            raise ValueError("workers 必须位于 1 到 32 之间")

        def parse_one(value: str | Path):
            source = Path(value)
            parsed = parse_path(source, enable_ocr=enable_ocr, parser_backend=pdf_parser)
            return source, parsed

        parsed_by_path = {}
        errors: list[dict[str, str]] = []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ragforge-parser") as executor:
            futures = {executor.submit(parse_one, path): Path(path) for path in paths}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    path, parsed = future.result()
                    parsed_by_path[path] = parsed
                except Exception as exc:  # report per-document failures to the caller
                    errors.append({"path": str(source), "error": str(exc)})

        imported = []
        for source in sorted(parsed_by_path):
            parsed = parsed_by_path[source]
            request = IngestDocumentRequest(
                title=parsed.title,
                content=parsed.content,
                source_uri=str(source.resolve()),
                format=parsed.format,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            try:
                response = self._ingest_blocks(request, list(parsed.blocks) or [ParsedBlock(parsed.content)])
                imported.append({"path": str(source), **response.model_dump()})
            except Exception as exc:
                errors.append({"path": str(source), "error": str(exc)})
        return {"requested": len(paths), "imported": imported, "failed": errors}

    def documents(self) -> list[dict[str, object]]:
        return self.repository.list_documents()

    def stats(self) -> dict[str, object]:
        return self.repository.stats()

    def search(self, request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        chunks, texts, bm25 = self._active_corpus()
        if not chunks:
            return SearchResponse(query=request.query, strategy=request.strategy, latency_ms=0.0, evidence=[])
        bm25_scores = bm25.score(request.query)
        query_vector = self.embedding.encode(request.query)
        vector_scores = [
            self.embedding.cosine(query_vector, chunk["vector"]) if len(query_vector) == len(chunk["vector"]) else -1.0
            for chunk in chunks
        ]
        bm25_ranking = sorted(range(len(chunks)), key=lambda index: bm25_scores[index], reverse=True)[: request.candidate_k]
        vector_ranking = sorted(range(len(chunks)), key=lambda index: vector_scores[index], reverse=True)[: request.candidate_k]
        if request.strategy == "bm25":
            fused = {index: bm25_scores[index] for index in bm25_ranking}
        elif request.strategy == "vector":
            fused = {index: vector_scores[index] for index in vector_ranking}
        elif request.strategy == "score":
            normalized_bm25, normalized_vector = minmax(bm25_scores), minmax(vector_scores)
            fused = {index: 0.45 * normalized_bm25[index] + 0.55 * normalized_vector[index] for index in range(len(chunks))}
        else:
            fused = rrf([bm25_ranking, vector_ranking])
        candidates = sorted(fused, key=fused.get, reverse=True)[: request.candidate_k]
        rerank_scores = {}
        if request.rerank:
            scores = self.reranker.score_many(request.query, [texts[index] for index in candidates])
            rerank_scores = dict(zip(candidates, scores, strict=True))
        if request.rerank:
            candidates.sort(key=lambda index: (rerank_scores[index], fused[index]), reverse=True)
        evidence: list[Evidence] = []
        for index in candidates[: request.top_k]:
            chunk = chunks[index]
            evidence.append(
                Evidence(
                    anchor=CitationAnchor(
                        evidence_id=str(chunk["id"]),
                        document_id=str(chunk["document_id"]),
                        document_title=str(chunk["document_title"]),
                        version_no=int(chunk["version_no"]),
                        page=chunk["page"],
                        heading=str(chunk["heading"]),
                        start_char=int(chunk["start_char"]),
                        end_char=int(chunk["end_char"]),
                        source_type=str(chunk["metadata"].get("anchor_type", "page" if chunk["page"] else "text")),
                        table_html=list(chunk["metadata"].get("table_html", [])),
                        start_time=chunk["metadata"].get("start_time"),
                        end_time=chunk["metadata"].get("end_time"),
                    ),
                    text=str(chunk["text"]),
                    bm25_score=round(bm25_scores[index], 6),
                    vector_score=round(vector_scores[index], 6),
                    fused_score=round(fused[index], 6),
                    rerank_score=round(rerank_scores.get(index, 0.0), 6),
                )
            )
        return SearchResponse(
            query=request.query,
            strategy=request.strategy,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            evidence=evidence,
        )

    def ask(self, request: SearchRequest) -> AskResponse:
        started = time.perf_counter()
        result = self.search(request)
        if not result.evidence:
            return AskResponse(
                answer="未找到足够的文档证据，建议补充问题或导入相关资料。",
                evidence=[],
                grounded=False,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        excerpts = []
        allowed_citations: set[str] = set()
        for item in result.evidence[:3]:
            anchor = item.anchor
            location = f"【{anchor.document_title} v{anchor.version_no}"
            if anchor.page is not None:
                location += f" 第{anchor.page}页"
            if anchor.start_time is not None:
                location += f" {anchor.start_time}"
            location += f" · {anchor.evidence_id}】"
            allowed_citations.add(location)
            excerpts.append(f"{item.text} {location}")
        if not self.generator.configured:
            return AskResponse(
                answer="\n\n".join(excerpts),
                evidence=result.evidence,
                grounded=True,
                model="extractive",
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        context = "\n\n".join(excerpts)
        answer = self.generator.answer(request.query, context)
        paragraphs = [paragraph.strip() for paragraph in answer.split("\n\n") if paragraph.strip()]
        invalid_citation = False
        for paragraph in paragraphs:
            citations = set(re.findall(r"【[^【】]+】", paragraph))
            if not citations.intersection(allowed_citations):
                invalid_citation = True
                break
            if any("chk_" in citation and citation not in allowed_citations for citation in citations):
                invalid_citation = True
                break
        if not paragraphs or invalid_citation:
            return AskResponse(
                answer=(
                    "模型生成的引用格式不符合要求，已自动切换为可核验的原文证据：\n\n"
                    + "\n\n".join(excerpts)
                ),
                evidence=result.evidence,
                grounded=True,
                model="extractive-fallback",
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        return AskResponse(
            answer=answer,
            evidence=result.evidence,
            grounded=True,
            model=self.generator.model or "unknown",
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    def evaluate(self, request: BenchmarkRequest) -> BenchmarkResponse:
        recalls: list[float] = []
        precisions: list[float] = []
        reciprocal_ranks: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []
        for item in request.items:
            result = self.search(
                SearchRequest(
                    query=item.query,
                    top_k=request.top_k,
                    candidate_k=max(request.candidate_k, request.top_k),
                    strategy=request.strategy,
                    rerank=request.rerank,
                )
            )
            predictions = [evidence.anchor.evidence_id for evidence in result.evidence]
            gold = set(item.gold_chunk_ids)
            hits = [position for position, chunk_id in enumerate(predictions, start=1) if chunk_id in gold]
            recalls.append(len(set(predictions) & gold) / len(gold))
            precisions.append(len(hits) / request.top_k)
            reciprocal_ranks.append(1 / hits[0] if hits else 0.0)
            dcg = sum(1 / math.log2(position + 1) for position in hits)
            ideal = sum(1 / math.log2(position + 1) for position in range(1, min(len(gold), request.top_k) + 1))
            ndcgs.append(dcg / ideal if ideal else 0.0)
            latencies.append(result.latency_ms)
        ordered_latencies = sorted(latencies)

        def percentile(percent: float) -> float:
            if len(ordered_latencies) == 1:
                return ordered_latencies[0]
            rank = (len(ordered_latencies) - 1) * percent
            lower = math.floor(rank)
            upper = math.ceil(rank)
            if lower == upper:
                return ordered_latencies[lower]
            return ordered_latencies[lower] + (ordered_latencies[upper] - ordered_latencies[lower]) * (rank - lower)

        metrics = {
            "recall_at_k": sum(recalls) / len(recalls),
            "precision_at_k": sum(precisions) / len(precisions),
            "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "ndcg_at_k": sum(ndcgs) / len(ndcgs),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "latency_count": len(latencies),
            "latency_p50_ms": percentile(0.50),
            "latency_p95_ms": percentile(0.95),
            "latency_p99_ms": percentile(0.99),
        }
        run_id = f"eval_{uuid4().hex[:12]}"
        self.repository.record_evaluation(
            run_id=run_id,
            dataset_name=request.dataset_name,
            config={
                "top_k": request.top_k,
                "candidate_k": request.candidate_k,
                "strategy": request.strategy,
                "rerank": request.rerank,
            },
            metrics=metrics,
            latency_ms=metrics["avg_latency_ms"],
        )
        return BenchmarkResponse(dataset_name=request.dataset_name, query_count=len(request.items), strategy=request.strategy, run_id=run_id, **metrics)
