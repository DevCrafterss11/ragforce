#!/usr/bin/env python3
"""Build an auditable Chinese financial-insurance source manifest from official catalogs.

This script only records publisher-origin URLs and metadata returned by the
National Financial Regulatory Administration and Insurance Association catalogs.
It never asks an LLM to write or expand corpus content.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

import httpx

from ragforge.corpus import load_authoritative_source_manifest


NFRA_ORIGIN = "https://www.nfra.gov.cn"
IACHINA_ORIGIN = "https://www.iachina.cn"
PBC_ORIGIN = "https://www.pbc.gov.cn"
CSRC_ORIGIN = "https://www.csrc.gov.cn"
IACHINA_LIST_URL = f"{IACHINA_ORIGIN}/module/web/jpage/dataproxy.jsp"
NFRA_LIST_URL = f"{NFRA_ORIGIN}/cbircweb/DocInfo/SelectDocByItemIdAndChild"
IACHINA_KNOWLEDGE_COLUMNS = (24, 8623, 81, 92, 95, 97, 44, 45)
NFRA_KNOWLEDGE_ITEM_IDS = (926, 925, 915, 927, 928, 4098, 4214)
PBC_KNOWLEDGE_CATALOGS = (
    "/tiaofasi/144941/index.html",
    "/rmyh/105145/index.html",
    "/huobizhengceersi/214481/index.html",
    "/xindaishichangsi/5443861/index.html",
    "/jinrongshichangsi/147160/index.html",
    "/jinrongwendingju/146766/index.html",
    "/diaochatongjisi/116219/index.html",
    "/zhifujiesuansi/128525/index.html",
    "/kejisi/146812/index.html",
    "/zhengxinguanliju/128332/index.html",
    "/fanxiqianju/135153/index.html",
    "/rmyh/3963412/index.html",
    "/goutongjiaoliu/113456/113466/index.html",
)
CSRC_KNOWLEDGE_CATALOGS = (
    "/csrc/c100028/common_xq_list.shtml",
)

INCLUDE_TERMS = ("保险", "金融", "银行", "消费者", "理赔", "风险", "资产管理", "数据安全", "担保", "信托")
EXCLUDE_TERMS = (
    "采购", "招标", "中标", "成交", "比选", "遴选", "招聘", "人事", "考试", "公示", "党建", "会议", "访问",
    "接收安置", "转业军官", "博士后", "新域名", "官方网站", "政府工作报告", "私有云", "出版项目", "废选", "废标", "更正", "就业", "读书", "防控工作致会员",
)
ARTICLE_LINK = re.compile(r'<a\s+href="(?P<href>/art/[^"?#]+\.html)"[^>]*>(?P<title>.*?)</a>', re.IGNORECASE | re.DOTALL)
PBC_ARTICLE_LINK = re.compile(
    r'<a\s+href="(?P<href>/[^"?#]+/index\.html)"[^>]*\btitle="(?P<title>[^"]+)"[^>]*\bistitle="true"',
    re.IGNORECASE,
)
PBC_CATALOG_LINK = re.compile(r'<a\s+href="(?P<href>/[^"?#]+/index\.html)"[^>]*>(?P<title>.*?)</a>', re.IGNORECASE | re.DOTALL)
META_TAG = re.compile(r"<meta\s+[^>]*name=[\"'](?P<name>[^\"']+)[\"'][^>]*content=[\"'](?P<content>[^\"']*)[\"'][^>]*>", re.IGNORECASE)
TAG = re.compile(r"<[^>]+>")


class CatalogPaginationLimit(RuntimeError):
    """An official catalog rejects further paginated requests."""


class CatalogPageUnavailable(RuntimeError):
    """A static catalog has no further page at the requested location."""


def _clean(value: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", value)).split())


def _is_relevant(title: str) -> bool:
    return any(term in title for term in INCLUDE_TERMS) and not _is_excluded(title)


def _is_excluded(title: str) -> bool:
    return any(term in title for term in EXCLUDE_TERMS)


def _date(value: str) -> str | None:
    match = re.search(r"\d{4}-\d{2}-\d{2}", value)
    return match.group(0) if match else None


def _date_from_pbc_url(value: str) -> str | None:
    match = re.search(r"/(20\d{2})(\d{2})(\d{2})\d{6,}/", value)
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else None


def _get(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    retries: int = 4,
    interval_seconds: float = 0.0,
) -> httpx.Response:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            if interval_seconds:
                time.sleep(interval_seconds)
            response = client.get(url, params=params)
            if response.status_code == 403:
                raise CatalogPaginationLimit(f"官方目录拒绝继续分页：{url}")
            if response.status_code == 404:
                raise CatalogPageUnavailable(f"官方目录没有更多页面：{url}")
            if response.status_code in {408, 425, 429} or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            return response
        except CatalogPaginationLimit:
            raise
        except CatalogPageUnavailable:
            raise
        except httpx.HTTPError as exc:
            error = exc
            if attempt + 1 < retries:
                # A catalog 403 is normally temporary rate limiting. Back off rather
                # than immediately retrying the same public service.
                time.sleep(max(2.0, interval_seconds) * (attempt + 1))
    raise RuntimeError(f"官方目录请求失败：{url}") from error


def _nfra_sources(
    client: httpx.Client,
    *,
    item_ids: Iterable[int],
    pages: int,
    interval_seconds: float,
) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_titles: set[str] = set()
    for item_id in item_ids:
        for page_index in range(1, pages + 1):
            try:
                response = _get(
                    client,
                    NFRA_LIST_URL,
                    params={"itemId": item_id, "pageSize": 50, "pageIndex": page_index},
                    interval_seconds=interval_seconds,
                )
            except CatalogPaginationLimit as exc:
                print(f"{exc}；保留已获得的该栏目结果并切换到下一个官方栏目。", file=sys.stderr)
                break
            rows = response.json().get("data", {}).get("rows", [])
            if not rows:
                break
            for row in rows:
                doc_id = str(row.get("docId", "")).strip()
                title = _clean(str(row.get("docSubtitle") or row.get("docTitle") or ""))
                published_at = _date(str(row.get("publishDate", "")))
                pdf_path = str(row.get("pdfFileUrl") or "").strip()
                title_key = "".join(title.split())
                if not doc_id or not title or not published_at or not pdf_path or not _is_relevant(title) or doc_id in seen or title_key in seen_titles:
                    continue
                seen.add(doc_id)
                seen_titles.add(title_key)
                sources.append({
                    "id": f"nfra_doc_{doc_id}",
                    "title": title,
                    "publisher": "国家金融监督管理总局",
                    "source_class": "financial_regulator",
                    "url": urljoin(NFRA_ORIGIN, pdf_path),
                    "landing_page": f"{NFRA_ORIGIN}/cn/view/pages/ItemDetail.html?docId={doc_id}&itemId={item_id}",
                    "published_at": published_at,
                    "format": "pdf",
                    "language": "zh-CN",
                    "jurisdiction": "CN",
                    "content_origin": "publisher_original",
                })
    return sources


def _iachina_page_sources(
    client: httpx.Client,
    *,
    column_ids: Iterable[int],
    pages: int,
    interval_seconds: float,
) -> list[dict[str, str]]:
    links: dict[str, str] = {}
    for column_id in column_ids:
        for page in range(1, pages + 1):
            response = _get(
                client,
                IACHINA_LIST_URL,
                params={
                    "page": page,
                    "webid": 1,
                    "path": "/",
                    "columnid": column_id,
                    "unitid": 1091,
                    "webname": "中国保险行业协会",
                    "permissiontype": 0,
                },
                interval_seconds=interval_seconds,
            )
            for match in ARTICLE_LINK.finditer(response.text):
                path = match.group("href")
                title = _clean(match.group("title"))
                if _is_relevant(title):
                    links.setdefault(path, title)

    sources: list[dict[str, str]] = []
    for path, fallback_title in links.items():
        article_url = urljoin(IACHINA_ORIGIN, path)
        response = _get(client, article_url, interval_seconds=interval_seconds)
        metadata = {match.group("name").lower(): _clean(match.group("content")) for match in META_TAG.finditer(response.text)}
        title = metadata.get("articletitle", fallback_title)
        published_at = _date(metadata.get("pubdate", "") or metadata.get("pubdate", ""))
        article_id = re.search(r"art_\d+_(\d+)\.html$", path)
        if article_id and published_at and _is_relevant(title):
            sources.append({
                "id": f"iachina_article_{article_id.group(1)}",
                "title": title,
                "publisher": "中国保险行业协会",
                "source_class": "industry_association",
                "url": article_url,
                "landing_page": article_url,
                "published_at": published_at,
                "format": "html",
                "language": "zh-CN",
                "jurisdiction": "CN",
                "content_origin": "publisher_original",
            })
    return sources


def _pbc_published_at(client: httpx.Client, article_url: str, *, interval_seconds: float) -> str | None:
    response = _get(client, article_url, interval_seconds=interval_seconds)
    metadata = {match.group("name").lower(): _clean(match.group("content")) for match in META_TAG.finditer(response.text)}
    return _date(metadata.get("pubdate", ""))


def _pbc_sources(
    client: httpx.Client,
    *,
    catalogs: Iterable[str],
    max_catalogs_per_root: int,
    max_sources: int,
    known_urls: set[str],
    interval_seconds: float,
) -> list[dict[str, str]]:
    """Collect dated, publisher-origin PBOC HTML records from public policy catalogs."""

    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for root_catalog in catalogs:
        root_prefix = root_catalog.removesuffix("index.html")
        pending = [root_catalog]
        visited_catalogs: set[str] = set()
        while pending and len(visited_catalogs) < max_catalogs_per_root and len(sources) < max_sources:
            catalog = pending.pop(0)
            if catalog in visited_catalogs:
                continue
            visited_catalogs.add(catalog)
            try:
                response = _get(client, urljoin(PBC_ORIGIN, catalog), interval_seconds=interval_seconds)
            except CatalogPageUnavailable:
                continue
            matches = list(PBC_ARTICLE_LINK.finditer(response.text))
            article_paths = {match.group("href") for match in matches}
            for match in matches:
                article_url = urljoin(PBC_ORIGIN, match.group("href"))
                title = _clean(match.group("title"))
                published_at = _date_from_pbc_url(article_url)
                if not title or _is_excluded(title) or article_url in seen or article_url in known_urls:
                    continue
                if not published_at:
                    published_at = _pbc_published_at(client, article_url, interval_seconds=interval_seconds)
                if not published_at:
                    continue
                seen.add(article_url)
                source_id = f"pbc_{hashlib.sha256(article_url.encode('utf-8')).hexdigest()[:20]}"
                sources.append({
                    "id": source_id,
                    "title": title,
                    "publisher": "中国人民银行",
                    "source_class": "financial_regulator",
                    "url": article_url,
                    "landing_page": article_url,
                    "published_at": published_at,
                    "format": "html",
                    "language": "zh-CN",
                    "jurisdiction": "CN",
                    "content_origin": "publisher_original",
                })
                if len(sources) >= max_sources:
                    break
            for match in PBC_CATALOG_LINK.finditer(response.text):
                catalog_path = match.group("href")
                if catalog_path.startswith(root_prefix) and catalog_path not in article_paths and catalog_path not in visited_catalogs:
                    pending.append(catalog_path)
    return sources


def _csrc_sources(
    client: httpx.Client,
    *,
    catalogs: Iterable[str],
    pages: int,
    max_sources: int,
    known_urls: set[str],
    interval_seconds: float,
) -> list[dict[str, str]]:
    """Collect central CSRC records from its public JSON catalog API."""

    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for catalog in catalogs:
        catalog_response = _get(client, urljoin(CSRC_ORIGIN, catalog), interval_seconds=interval_seconds)
        metadata = {match.group("name").lower(): _clean(match.group("content")) for match in META_TAG.finditer(catalog_response.text)}
        channel_id = metadata.get("channelid", "")
        if not channel_id:
            raise RuntimeError(f"证监会目录缺少 channelid：{catalog}")
        for page in range(1, pages + 1):
            response = _get(
                client,
                f"{CSRC_ORIGIN}/searchList/{channel_id}",
                params={"_isAgg": "true", "_isJson": "true", "_pageSize": 18, "_template": "index", "_rangeTimeGte": "", "_channelName": "", "page": page},
                interval_seconds=interval_seconds,
            )
            rows = response.json().get("data", {}).get("results", [])
            if not rows:
                break
            for row in rows:
                article_url = urljoin(CSRC_ORIGIN, str(row.get("url", "")).strip())
                title = _clean(str(row.get("title", "")))
                published_at = _date(str(row.get("publishedTimeStr", "")))
                if not article_url or not title or not published_at or _is_excluded(title) or article_url in seen or article_url in known_urls:
                    continue
                seen.add(article_url)
                sources.append({
                    "id": f"csrc_{hashlib.sha256(article_url.encode('utf-8')).hexdigest()[:20]}",
                    "title": title,
                    "publisher": "中国证券监督管理委员会",
                    "source_class": "financial_regulator",
                    "url": article_url,
                    "landing_page": article_url,
                    "published_at": published_at,
                    "format": "html",
                    "language": "zh-CN",
                    "jurisdiction": "CN",
                    "content_origin": "publisher_original",
                })
                if len(sources) >= max_sources:
                    return sources
    return sources


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _excluded_source_ids(path: str | Path) -> set[str]:
    exclusion_path = Path(path)
    if not exclusion_path.is_file():
        return set()
    payload = json.loads(exclusion_path.read_text(encoding="utf-8"))
    return {str(row["id"]) for row in payload.get("excluded_sources", []) if str(row.get("id", "")).strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="从金融监管机构和保险行业协会官方目录构建中文语料清单")
    parser.add_argument("--base-manifest", default="data/official_sources_seed.json")
    parser.add_argument(
        "--verified-baseline",
        help="已下载并校验过的来源清单；用于目录暂不可用时增量扩展，仍会应用排除台账。",
    )
    parser.add_argument("--output", default="data/official_sources_expanded.json")
    parser.add_argument("--report", default="data/processed/official_zh_manifest_build_report.json")
    parser.add_argument("--target", type=int, default=600)
    parser.add_argument("--nfra-target", type=int, default=350)
    parser.add_argument("--nfra-pages", type=int, default=30)
    parser.add_argument(
        "--nfra-item-id",
        dest="nfra_item_ids",
        action="append",
        type=int,
        help="监管总局公开知识栏目 ID。缺省时使用政策、公告、规章、解读和统计栏目。",
    )
    parser.add_argument("--iachina-pages", type=int, default=12)
    parser.add_argument(
        "--iachina-column-id",
        dest="iachina_column_ids",
        action="append",
        type=int,
        help="中保协公开知识栏目 ID。缺省时使用自律、标准、条款、维权、文件、报告和研究栏目。",
    )
    parser.add_argument("--per-request-seconds", type=float, default=0.4)
    parser.add_argument("--pbc-pages", type=int, default=12, help="每个人民银行公开栏目最多遍历的子目录数。")
    parser.add_argument("--pbc-per-request-seconds", type=float, default=0.2)
    parser.add_argument("--pbc-max-sources", type=int, help="单次构建最多新增的人民银行来源数，用于断点续跑。")
    parser.add_argument("--csrc-pages", type=int, default=20)
    parser.add_argument("--csrc-per-request-seconds", type=float, default=0.1)
    parser.add_argument("--exclusions", default="data/source_exclusions.json")
    args = parser.parse_args()
    if args.target < 1 or args.nfra_target < 0 or args.pbc_pages < 0 or args.csrc_pages < 0 or (args.pbc_max_sources is not None and args.pbc_max_sources < 0):
        parser.error("target 必须为正数，nfra-target、pbc-pages、csrc-pages 和 pbc-max-sources 不能为负数")

    base = load_authoritative_source_manifest(args.base_manifest)
    excluded_ids = _excluded_source_ids(args.exclusions)
    baseline_sources: list[dict[str, str]] = []
    if args.verified_baseline:
        baseline_sources = list(load_authoritative_source_manifest(args.verified_baseline)["sources"])

    selected: list[dict[str, str]] = []
    existing_ids: set[str] = set()
    existing_urls: set[str] = set()
    existing_pages: set[str] = set()
    for source in [*base["sources"], *baseline_sources]:
        if source["id"] in excluded_ids or source["id"] in existing_ids or source["url"] in existing_urls:
            continue
        selected.append(source)
        existing_ids.add(source["id"])
        existing_urls.add(source["url"])
        existing_pages.add(source["landing_page"])
    initial_source_count = len(selected)
    with httpx.Client(
        follow_redirects=True,
        timeout=30,
        trust_env=False,
        headers={"User-Agent": "Mozilla/5.0 (compatible; RAGForge source-manifest-builder/0.1)"},
    ) as client:
        nfra = _nfra_sources(
            client,
            item_ids=args.nfra_item_ids or NFRA_KNOWLEDGE_ITEM_IDS,
            pages=args.nfra_pages,
            interval_seconds=args.per_request_seconds,
        )
        iachina = _iachina_page_sources(
            client,
            column_ids=args.iachina_column_ids or IACHINA_KNOWLEDGE_COLUMNS,
            pages=args.iachina_pages,
            interval_seconds=args.per_request_seconds,
        )
        csrc = _csrc_sources(
            client,
            catalogs=CSRC_KNOWLEDGE_CATALOGS,
            pages=args.csrc_pages,
            max_sources=max(0, args.target - initial_source_count),
            known_urls=existing_urls,
            interval_seconds=args.csrc_per_request_seconds,
        )
        pbc = _pbc_sources(
            client,
            catalogs=PBC_KNOWLEDGE_CATALOGS,
            max_catalogs_per_root=args.pbc_pages,
            max_sources=args.pbc_max_sources if args.pbc_max_sources is not None else max(0, args.target - initial_source_count),
            known_urls=existing_urls,
            interval_seconds=args.pbc_per_request_seconds,
        )

    nfra_limit = min(max(0, args.target - len(selected)), args.nfra_target)
    for source in nfra:
        if len(selected) >= initial_source_count + nfra_limit:
            break
        if source["id"] not in excluded_ids and source["id"] not in existing_ids and source["url"] not in existing_urls and source["landing_page"] not in existing_pages:
            selected.append(source)
            existing_ids.add(source["id"])
            existing_urls.add(source["url"])
            existing_pages.add(source["landing_page"])
    for source in iachina + csrc + pbc + nfra:
        if len(selected) >= args.target:
            break
        if source["id"] not in excluded_ids and source["id"] not in existing_ids and source["url"] not in existing_urls and source["landing_page"] not in existing_pages:
            selected.append(source)
            existing_ids.add(source["id"])
            existing_urls.add(source["url"])
            existing_pages.add(source["landing_page"])

    manifest = {**base, "sources": selected}
    output = Path(args.output)
    temporary = output.with_suffix(f"{output.suffix}.validate")
    _write_json_atomic(temporary, manifest)
    try:
        load_authoritative_source_manifest(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    _write_json_atomic(output, manifest)
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "target": args.target,
        "selected": len(selected),
        "verified_baseline_source_count": len(baseline_sources),
        "nfra_candidates": len(nfra),
        "iachina_candidates": len(iachina),
        "csrc_candidates": len(csrc),
        "pbc_candidates": len(pbc),
        "excluded_source_count": len(excluded_ids),
        "publisher_counts": {
            "国家金融监督管理总局": sum(source["publisher"] == "国家金融监督管理总局" for source in selected),
            "中国保险行业协会": sum(source["publisher"] == "中国保险行业协会" for source in selected),
            "中国人民银行": sum(source["publisher"] == "中国人民银行" for source in selected),
            "中国证券监督管理委员会": sum(source["publisher"] == "中国证券监督管理委员会" for source in selected),
        },
        "source_policy": "仅从国家金融监督管理总局、中国保险行业协会、中国人民银行和中国证券监督管理委员会官方目录读取 URL、标题和发布日期；没有生成或改写正文。",
    }
    _write_json_atomic(Path(args.report), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if len(selected) < args.target:
        raise SystemExit(f"只找到 {len(selected)} 份符合筛选规则的来源，未达到 {args.target} 份目标")


if __name__ == "__main__":
    main()
