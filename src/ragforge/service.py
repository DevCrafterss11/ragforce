"""Application service for ingestion, evidence retrieval, grounded answers, and evaluation."""

from __future__ import annotations

import hashlib
import json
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
from ragforge.vector_index import VectorIndex, build_vector_index


SHORT_CITATION_PATTERN = re.compile(r"\[E[1-9][0-9]*\]")


def _is_structural_paragraph(paragraph: str) -> bool:
    """Allow short headings/lead-ins that carry no standalone factual claim."""

    plain = re.sub(r"[*_#`>\s]", "", paragraph)
    return len(plain) <= 60 and (plain.endswith(("：", ":")) or bool(re.fullmatch(r"[一二三四五六七八九十0-9.、-]+", plain)))


def _canonicalize_answer(answer: str, citations: dict[str, str]) -> str | None:
    """Validate model-owned labels, then replace them with server-owned display citations."""

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", answer) if paragraph.strip()]
    if not paragraphs:
        return None
    cited = False
    for paragraph in paragraphs:
        labels = SHORT_CITATION_PATTERN.findall(paragraph)
        if not labels and _is_structural_paragraph(paragraph):
            continue
        if not labels or any(label not in citations for label in labels):
            return None
        cited = True
        if re.search(r"\bchk_[A-Za-z0-9_-]+\b", paragraph):
            return None
    if not cited:
        return None
    canonical = SHORT_CITATION_PATTERN.sub(lambda match: citations[match.group(0)], answer).strip()
    canonical = re.sub(r"\*\*(.+?)\*\*", r"\1", canonical)
    canonical = re.sub(r"(?m)^\s*[*-]\s+", "• ", canonical)
    canonical = re.sub(r"(?m)^#{1,6}\s+", "", canonical)
    return canonical


def _parse_verification(raw: str, allowed_labels: set[str]) -> tuple[list[str], str, list[str], list[str]] | None:
    """Tolerate common JSON wrappers while trusting only server-issued labels."""

    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    object_start = text.find("{")
    if object_start < 0:
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[object_start:])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    labels = payload.get("verified_labels", payload.get("verified_evidence", payload.get("supported_evidence")))
    status = payload.get("coverage_status", payload.get("status"))
    covered = payload.get("covered_aspects", [])
    missing = payload.get("missing_aspects", [])
    if not isinstance(labels, list) or not isinstance(status, str):
        return None
    status = {
        "full": "verified",
        "sufficient": "verified",
        "insufficient": "partial",
    }.get(status.strip().lower(), status.strip().lower())
    if status not in {"verified", "partial"}:
        return None
    normalized_labels = []
    for label in labels:
        if not isinstance(label, str):
            return None
        normalized = label.strip().upper()
        if re.fullmatch(r"E[1-9][0-9]*", normalized):
            normalized = f"[{normalized}]"
        if normalized not in allowed_labels:
            return None
        normalized_labels.append(normalized)
    if not isinstance(covered, list) or not isinstance(missing, list):
        return None
    if not all(isinstance(value, str) and value.strip() for value in covered + missing):
        return None
    unique_labels = list(dict.fromkeys(normalized_labels))
    if status == "verified" and not unique_labels:
        return None
    return unique_labels, status, covered, missing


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
        self._corpus_cache: tuple[list[dict[str, object]], list[str], BM25, VectorIndex] | None = None
        self._corpus_lock = RLock()
        self._ingest_lock = RLock()

    def _invalidate_corpus_cache(self) -> None:
        with self._corpus_lock:
            self._corpus_cache = None

    def _active_corpus(self) -> tuple[list[dict[str, object]], list[str], BM25, VectorIndex]:
        with self._corpus_lock:
            if self._corpus_cache is None:
                chunks = self.repository.active_chunks()
                texts = [str(chunk["text"]) for chunk in chunks]
                vectors = [chunk["vector"] for chunk in chunks]
                self._corpus_cache = (chunks, texts, BM25(texts), build_vector_index(vectors))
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
        content_hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in draft_texts]
        cached = self.repository.get_cached_embeddings(self.embedding.name, content_hashes)
        missing_texts = [
            text
            for text, content_hash in zip(draft_texts, content_hashes, strict=True)
            if content_hash not in cached
        ]
        missing_hashes = [
            content_hash
            for content_hash in content_hashes
            if content_hash not in cached
        ]
        if missing_texts:
            encoded = self.embedding.encode_passages(missing_texts)
            cached.update(dict(zip(missing_hashes, encoded, strict=True)))
            self.repository.store_cached_embeddings(self.embedding.name, dict(zip(missing_hashes, encoded, strict=True)))
        vectors = [cached[content_hash] for content_hash in content_hashes]
        chunks = [
            {
                "id": f"chk_{uuid4().hex[:16]}",
                "ordinal": ordinal,
                "page": block.page,
                "heading": draft.heading,
                "start_char": draft.start_char,
                "end_char": draft.end_char,
                "text": draft.text,
                "metadata": {
                    "format": request.format,
                    "embedding_model": self.embedding.name,
                    "content_hash": content_hash,
                    **block.metadata,
                },
                "vector": vector,
            }
            for (ordinal, draft, block), vector, content_hash in zip(drafts, vectors, content_hashes, strict=True)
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
        stage_latency_ms: dict[str, float] = {}
        stage_started = time.perf_counter()
        chunks, texts, bm25, vector_index = self._active_corpus()
        stage_latency_ms["corpus"] = round((time.perf_counter() - stage_started) * 1000, 3)
        if not chunks:
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return SearchResponse(
                query=request.query,
                strategy=request.strategy,
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
                evidence=[],
            )
        stage_started = time.perf_counter()
        bm25_scores = bm25.score(request.query)
        stage_latency_ms["bm25"] = round((time.perf_counter() - stage_started) * 1000, 3)
        stage_started = time.perf_counter()
        query_vector = self.embedding.encode_query(request.query)
        stage_latency_ms["query_embedding"] = round((time.perf_counter() - stage_started) * 1000, 3)
        stage_started = time.perf_counter()
        vector_scores, vector_ranking = vector_index.search(query_vector, top_k=request.candidate_k)
        stage_latency_ms["vector_scoring"] = round((time.perf_counter() - stage_started) * 1000, 3)
        stage_started = time.perf_counter()
        bm25_ranking = sorted(range(len(chunks)), key=lambda index: bm25_scores[index], reverse=True)[: request.candidate_k]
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
        stage_latency_ms["fusion"] = round((time.perf_counter() - stage_started) * 1000, 3)
        rerank_scores = {}
        stage_started = time.perf_counter()
        if request.rerank:
            scores = self.reranker.score_many(request.query, [texts[index] for index in candidates])
            rerank_scores = dict(zip(candidates, scores, strict=True))
        if request.rerank:
            candidates.sort(key=lambda index: (rerank_scores[index], fused[index]), reverse=True)
        stage_latency_ms["rerank"] = round((time.perf_counter() - stage_started) * 1000, 3)
        stage_started = time.perf_counter()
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
        stage_latency_ms["response_build"] = round((time.perf_counter() - stage_started) * 1000, 3)
        total = round((time.perf_counter() - started) * 1000, 3)
        stage_latency_ms["total"] = total
        return SearchResponse(
            query=request.query,
            strategy=request.strategy,
            latency_ms=total,
            stage_latency_ms=stage_latency_ms,
            evidence=evidence,
        )

    def ask(self, request: SearchRequest) -> AskResponse:
        started = time.perf_counter()
        result = self.search(request)
        stage_latency_ms = {"search": result.latency_ms, "verification": 0.0, "generation": 0.0, "citation_repair": 0.0}
        if not result.evidence:
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return AskResponse(
                answer="未找到足够的文档证据，建议补充问题或导入相关资料。",
                evidence=[],
                grounded=False,
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
            )
        context_excerpts = []
        citations: dict[str, str] = {}
        evidence_by_label: dict[str, Evidence] = {}
        for index, item in enumerate(result.evidence, start=1):
            anchor = item.anchor
            label = f"[E{index}]"
            citations[label] = f"[{index}]"
            evidence_by_label[label] = item
            context_excerpts.append(
                f"{label}\n文档：{anchor.document_title}\n版本：v{anchor.version_no}"
                + (f"\n页码：{anchor.page}" if anchor.page is not None else "")
                + (f"\n时间：{anchor.start_time}" if anchor.start_time is not None else "")
                + f"\n原文：{item.text}"
            )
        if not self.generator.configured:
            fallback_excerpts = self._fallback_excerpts(result.evidence[:3])
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return AskResponse(
                answer="\n\n".join(fallback_excerpts),
                evidence=result.evidence,
                grounded=True,
                model="extractive",
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
            )
        context = "\n\n".join(context_excerpts)
        verification_started = time.perf_counter()
        try:
            verification = _parse_verification(
                self.generator.verify_evidence(request.query, context),
                set(evidence_by_label),
            )
        except Exception:
            verification = None
        stage_latency_ms["verification"] = round((time.perf_counter() - verification_started) * 1000, 3)
        if verification is None:
            fallback_excerpts = self._fallback_excerpts(result.evidence[:3])
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return AskResponse(
                answer="证据复核未能返回有效结果，已改为展示可核验的原文证据：\n\n" + "\n\n".join(fallback_excerpts),
                evidence=result.evidence,
                grounded=True,
                model="extractive-verification-fallback",
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
                verification_status="failed",
            )
        verified_labels, verification_status, covered_aspects, missing_aspects = verification
        verified_ids = {evidence_by_label[label].anchor.evidence_id for label in verified_labels}
        evidence = [
            item.model_copy(update={"verified": item.anchor.evidence_id in verified_ids})
            for item in result.evidence
        ]
        if not verified_labels:
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return AskResponse(
                answer="当前检索到资料，但没有足够证据可以确认回答该问题。",
                evidence=evidence,
                grounded=False,
                model="evidence-verifier",
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
                verification_status="partial",
                covered_aspects=covered_aspects,
                missing_aspects=missing_aspects,
            )
        verified_context = "\n\n".join(
            excerpt for excerpt in context_excerpts if excerpt.split("\n", 1)[0] in set(verified_labels)
        )
        verified_citations = {label: citations[label] for label in verified_labels}
        generation_started = time.perf_counter()
        draft = self.generator.answer(request.query, verified_context)
        stage_latency_ms["generation"] = round((time.perf_counter() - generation_started) * 1000, 3)
        answer = _canonicalize_answer(draft, verified_citations)
        if answer is None:
            repair_started = time.perf_counter()
            try:
                repaired = self.generator.repair_citations(request.query, verified_context, draft)
            except Exception:
                repaired = ""
            stage_latency_ms["citation_repair"] = round((time.perf_counter() - repair_started) * 1000, 3)
            answer = _canonicalize_answer(repaired, verified_citations)
        if answer is None:
            fallback_excerpts = self._fallback_excerpts([evidence_by_label[label] for label in verified_labels])
            total = round((time.perf_counter() - started) * 1000, 3)
            stage_latency_ms["total"] = total
            return AskResponse(
                answer=(
                    "模型两次生成均未通过引用校验，已自动切换为可核验的原文证据：\n\n"
                    + "\n\n".join(fallback_excerpts)
                ),
                evidence=evidence,
                grounded=True,
                model="extractive-fallback",
                latency_ms=total,
                stage_latency_ms=stage_latency_ms,
                verification_status=verification_status,
                covered_aspects=covered_aspects,
                missing_aspects=missing_aspects,
            )
        total = round((time.perf_counter() - started) * 1000, 3)
        stage_latency_ms["total"] = total
        return AskResponse(
            answer=answer,
            evidence=evidence,
            grounded=True,
            model=self.generator.model or "unknown",
            latency_ms=total,
            stage_latency_ms=stage_latency_ms,
            verification_status=verification_status,
            covered_aspects=covered_aspects,
            missing_aspects=missing_aspects,
        )

    @staticmethod
    def _fallback_excerpts(evidence: list[Evidence]) -> list[str]:
        excerpts = []
        for item in evidence:
            anchor = item.anchor
            location = f"【{anchor.document_title} v{anchor.version_no}"
            if anchor.page is not None:
                location += f" 第{anchor.page}页"
            if anchor.start_time is not None:
                location += f" {anchor.start_time}"
            excerpts.append(f"{item.text} {location} · {anchor.evidence_id}】")
        return excerpts

    def evaluate(self, request: BenchmarkRequest) -> BenchmarkResponse:
        recalls: list[float] = []
        precisions: list[float] = []
        reciprocal_ranks: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []
        category_values: dict[str, dict[str, list[float]]] = {}
        dimension_values: dict[str, dict[str, dict[str, list[float]]]] = {}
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
            latencies.append(result.latency_ms)
            if not item.answerable:
                continue
            gold = set(item.gold_chunk_ids)
            hits = [position for position, chunk_id in enumerate(predictions, start=1) if chunk_id in gold]
            recall = len(set(predictions) & gold) / len(gold)
            precision = len(hits) / request.top_k
            reciprocal_rank = 1 / hits[0] if hits else 0.0
            dcg = sum(1 / math.log2(position + 1) for position in hits)
            ideal = sum(1 / math.log2(position + 1) for position in range(1, min(len(gold), request.top_k) + 1))
            ndcg = dcg / ideal if ideal else 0.0
            recalls.append(recall)
            precisions.append(precision)
            reciprocal_ranks.append(reciprocal_rank)
            ndcgs.append(ndcg)
            values = category_values.setdefault(
                item.category,
                {"recall_at_k": [], "precision_at_k": [], "mrr": [], "ndcg_at_k": []},
            )
            values["recall_at_k"].append(recall)
            values["precision_at_k"].append(precision)
            values["mrr"].append(reciprocal_rank)
            values["ndcg_at_k"].append(ndcg)
            for dimension, value in item.dimensions.items():
                if not value:
                    continue
                dimension_samples = dimension_values.setdefault(dimension, {}).setdefault(
                    value,
                    {"recall_at_k": [], "precision_at_k": [], "mrr": [], "ndcg_at_k": []},
                )
                dimension_samples["recall_at_k"].append(recall)
                dimension_samples["precision_at_k"].append(precision)
                dimension_samples["mrr"].append(reciprocal_rank)
                dimension_samples["ndcg_at_k"].append(ndcg)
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
        category_metrics = {
            category: {
                "query_count": len(values["recall_at_k"]),
                **{name: sum(samples) / len(samples) for name, samples in values.items()},
            }
            for category, values in sorted(category_values.items())
        }
        dimension_metrics = {
            dimension: {
                value: {
                    "query_count": len(samples["recall_at_k"]),
                    **{name: sum(values) / len(values) for name, values in samples.items()},
                }
                for value, samples in sorted(grouped_values.items())
            }
            for dimension, grouped_values in sorted(dimension_values.items())
        }
        answerable_query_count = sum(item.answerable for item in request.items)
        unanswerable_query_count = len(request.items) - answerable_query_count
        run_id = f"eval_{uuid4().hex[:12]}"
        self.repository.record_evaluation(
            run_id=run_id,
            dataset_name=request.dataset_name,
            config={
                "top_k": request.top_k,
                "candidate_k": request.candidate_k,
                "strategy": request.strategy,
                "rerank": request.rerank,
                "answerable_query_count": answerable_query_count,
                "unanswerable_query_count": unanswerable_query_count,
            },
            metrics={**metrics, "category_metrics": category_metrics, "dimension_metrics": dimension_metrics},
            latency_ms=metrics["avg_latency_ms"],
        )
        return BenchmarkResponse(
            dataset_name=request.dataset_name,
            query_count=len(request.items),
            answerable_query_count=answerable_query_count,
            unanswerable_query_count=unanswerable_query_count,
            strategy=request.strategy,
            category_metrics=category_metrics,
            dimension_metrics=dimension_metrics,
            run_id=run_id,
            **metrics,
        )
