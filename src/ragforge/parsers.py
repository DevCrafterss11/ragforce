"""Local, page-aware document parsers.

All parsing stays on the machine.  A parser returns blocks instead of a single
opaque string so that retrieval citations can retain PDF page, PPT slide and
table HTML anchors.  OCR is intentionally opt-in: it is only invoked for PDF
pages with insufficient embedded text.
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    content: str
    format: str
    blocks: tuple[ParsedBlock, ...] = ()


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self._skip_depth = 0
        self._main_depth = 0

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in self._SKIP_TAGS:
            self._skip_depth += 1
        attributes = {key.lower(): (value or "").lower() for key, value in attrs}
        if lowered == "main" or attributes.get("role") == "main":
            self._main_depth += 1

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if lowered == "main" and self._main_depth:
            self._main_depth -= 1

    def handle_data(self, data: str) -> None:
        value = re.sub(r"\s+", " ", data).strip()
        if value and not self._skip_depth:
            self.parts.append(value)
            if self._main_depth:
                self.main_parts.append(value)

    @property
    def text(self) -> str:
        # Prefer the semantic main element when it contains meaningful text;
        # otherwise retain the body text for older public-sector pages.
        selected = self.main_parts if len(" ".join(self.main_parts)) >= 200 else self.parts
        return "\n".join(selected)


_TIMECODE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}(?:[.,]\d{1,3})?)"
)


def _parse_subtitles(source: Path) -> ParsedDocument:
    """Keep subtitle cue timing as a first-class citation anchor."""

    content = source.read_text(encoding="utf-8").replace("\r\n", "\n")
    blocks: list[ParsedBlock] = []
    for cue in re.split(r"\n\s*\n", content):
        lines = [line.strip() for line in cue.splitlines() if line.strip() and line.strip() != "WEBVTT"]
        timing_index = next((index for index, line in enumerate(lines) if _TIMECODE.search(line)), None)
        if timing_index is None:
            continue
        match = _TIMECODE.search(lines[timing_index])
        assert match is not None
        text = "\n".join(line for line in lines[timing_index + 1 :] if not line.isdigit()).strip()
        if text:
            blocks.append(ParsedBlock(text, metadata={
                "anchor_type": "video",
                "start_time": match.group("start").replace(",", "."),
                "end_time": match.group("end").replace(",", "."),
            }))
    if not blocks:
        blocks = [ParsedBlock(content, metadata={"anchor_type": "subtitle"})]
    return ParsedDocument(source.stem, "\n".join(block.text for block in blocks), source.suffix.lstrip("."), tuple(blocks))


def _format_timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _should_ocr(text: str, has_raster_image: bool) -> bool:
    """Only OCR image-backed pages; do not treat blank/page-number-only pages as scans."""

    return has_raster_image and len(re.sub(r"\s+", "", text)) < 24


@lru_cache(maxsize=2)
def _whisper_model(model_name: str, device: str, compute_type: str, download_root: str):
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    return WhisperModel(model_name, device=device, compute_type=compute_type, download_root=download_root)


def _parse_media(source: Path) -> ParsedDocument:
    """Transcribe local audio/video with faster-whisper and retain cue times."""

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError("解析音视频需要 faster-whisper；安装：pip install -e '.[media]'") from exc
    model_name = os.environ.get("RAGFORGE_WHISPER_MODEL", "small")
    device = os.environ.get("RAGFORGE_WHISPER_DEVICE", "cpu")
    compute_type = os.environ.get("RAGFORGE_WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16")
    model = _whisper_model(model_name, device, compute_type, os.environ.get("RAGFORGE_MODEL_CACHE", "data/models"))
    segments, info = model.transcribe(str(source), language=os.environ.get("RAGFORGE_WHISPER_LANGUAGE", "zh"), vad_filter=True)
    blocks = tuple(
        ParsedBlock(
            segment.text.strip(),
            metadata={
                "anchor_type": "video",
                "start_time": _format_timestamp(float(segment.start)),
                "end_time": _format_timestamp(float(segment.end)),
                "language": getattr(info, "language", "zh"),
                "transcription_model": model_name,
            },
        )
        for segment in segments
        if segment.text.strip()
    )
    if not blocks:
        raise ValueError(f"音视频未识别到可索引文本：{source.name}")
    return ParsedDocument(source.stem, "\n".join(block.text for block in blocks), source.suffix.lstrip("."), blocks)


def _missing(package: str, suffix: str) -> ValueError:
    return ValueError(f"解析 {suffix} 需要可选依赖 {package}；安装：pip install -e '.[documents]'")


def _table_html(rows: list[list[object]]) -> str:
    """Preserve table structure in an inspectable, safe HTML fragment."""

    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell or '').strip())}</td>" for cell in row)
        body.append(f"<tr>{cells}</tr>")
    return "<table><tbody>" + "".join(body) + "</tbody></table>"


@lru_cache(maxsize=1)
def _paddle_structure_pipeline():
    from paddleocr import PPStructureV3  # type: ignore[import-not-found]

    return PPStructureV3(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
        use_seal_recognition=False,
    )


def _ocr_page(pdf_path: Path, page_number: int) -> tuple[str, list[str]]:
    """Run PaddleOCR PP-StructureV3 for a scanned page when explicitly installed.

    PDF rendering is delegated to PyMuPDF because PaddleOCR operates on image
    arrays.  Imports are local so text PDFs do not need OCR dependencies.
    """

    try:
        import fitz  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from paddleocr import PPStructureV3  # type: ignore[import-not-found] # noqa: F401
    except ImportError as exc:
        raise _missing("paddleocr、paddlepaddle、pymupdf", ".pdf（扫描页 OCR）") from exc
    document = fitz.open(pdf_path)
    page = document.load_page(page_number - 1)
    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    result = _paddle_structure_pipeline().predict(
        input=image,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
        use_seal_recognition=False,
        use_table_recognition=True,
    )
    texts: list[str] = []
    tables: list[str] = []
    for page_result in result:
        markdown = getattr(page_result, "markdown", {})
        markdown_text = markdown.get("markdown_texts", "") if isinstance(markdown, dict) else ""
        if isinstance(markdown_text, str) and markdown_text.strip():
            texts.append(markdown_text.strip())
        for table_result in page_result.get("table_res_list", []):
            table = table_result.get("pred_html")
            if isinstance(table, str) and table.strip():
                tables.append(table)
    return "\n".join(part for part in texts if part), tables


def _parse_pdf(source: Path, *, enable_ocr: bool) -> ParsedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise _missing("pypdf", ".pdf") from exc
    reader = PdfReader(str(source))
    table_by_page: dict[int, list[str]] = {}
    try:
        import pdfplumber  # type: ignore[import-not-found]

        with pdfplumber.open(source) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                tables = [table for table in page.extract_tables() if table]
                if tables:
                    table_by_page[number] = [_table_html(table) for table in tables]
    except ImportError:
        pass
    blocks: list[ParsedBlock] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        ocr_used = False
        tables = list(table_by_page.get(number, []))
        if enable_ocr and _should_ocr(text, bool(page.images)):
            text, ocr_tables = _ocr_page(source, number)
            tables = [*tables, *ocr_tables]
            text = text.strip()
            ocr_used = True
        if re.fullmatch(r"\d{1,4}", text):
            text = ""
        rendered_tables = "\n".join(re.sub(r"<[^>]+>", " ", value) for value in tables)
        block_text = "\n".join(part for part in [text, rendered_tables] if part).strip()
        if block_text:
            blocks.append(ParsedBlock(block_text, page=number, metadata={"table_html": tables, "ocr_used": ocr_used}))
    content = "\n\n".join(f"[第{block.page}页]\n{block.text}" for block in blocks)
    return ParsedDocument(title=source.stem, content=content, format="pdf", blocks=tuple(blocks))


def _parse_pdf_deepdoc(source: Path) -> ParsedDocument:
    """Use RAGFlow DeepDoc when its repository/package is installed locally.

    DeepDoc provides layout, OCR and table-structure recognition.  It is kept
    optional because it has its own model/runtime footprint; callers must opt
    in with ``parser_backend='deepdoc'`` rather than silently changing parser
    behavior in production.
    """

    try:
        from deepdoc.parser import PdfParser  # type: ignore[import-not-found]
    except ImportError as exc:
        raise _missing("RAGFlow DeepDoc（从 infiniflow/ragflow 安装并准备其模型）", ".pdf") from exc
    boxes, tables = PdfParser()(str(source), auto_rotate_tables=True)
    grouped: dict[int, list[str]] = {}
    for box in boxes:
        page = int(box.get("page_number", box.get("page", 0))) + 1
        text = str(box.get("text", box.get("content", ""))).strip()
        if text:
            grouped.setdefault(page, []).append(text)
    table_html: dict[int, list[str]] = {}
    for table in tables:
        page = int(table.get("page_number", table.get("page", 0))) + 1
        value = table.get("html", table.get("content", ""))
        if isinstance(value, str) and value.strip():
            table_html.setdefault(page, []).append(value)
    blocks = tuple(
        ParsedBlock("\n".join(texts), page=page, metadata={"parser_backend": "deepdoc", "table_html": table_html.get(page, [])})
        for page, texts in sorted(grouped.items())
    )
    return ParsedDocument(source.stem, "\n\n".join(f"[第{block.page}页]\n{block.text}" for block in blocks), "pdf", blocks)


def _parse_docx(source: Path) -> ParsedDocument:
    try:
        from docx import Document
    except ImportError as exc:
        raise _missing("python-docx", ".docx") from exc
    document = Document(str(source))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    html_tables = []
    for index, table in enumerate(document.tables, start=1):
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        html_tables.append(_table_html(rows))
        parts.append(f"[表格 {index}]\n" + "\n".join(" | ".join(row) for row in rows))
    text = "\n".join(parts)
    return ParsedDocument(source.stem, text, "docx", (ParsedBlock(text, metadata={"table_html": html_tables}),))


def _parse_pptx(source: Path) -> ParsedDocument:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise _missing("python-pptx", ".pptx") from exc
    deck = Presentation(str(source))
    blocks = []
    for number, slide in enumerate(deck.slides, start=1):
        texts = [shape.text for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
        if texts:
            blocks.append(ParsedBlock("\n".join(texts), page=number, metadata={"anchor_type": "slide"}))
    content = "\n\n".join(f"[第{block.page}页幻灯片]\n{block.text}" for block in blocks)
    return ParsedDocument(source.stem, content, "pptx", tuple(blocks))


def _parse_workbook(source: Path) -> ParsedDocument:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise _missing("openpyxl", source.suffix) from exc
    workbook = load_workbook(source, read_only=True, data_only=True)
    blocks = []
    for sheet in workbook.worksheets:
        rows = [[cell for cell in row] for row in sheet.iter_rows(values_only=True)]
        nonempty = [[cell for cell in row if cell is not None and str(cell).strip()] for row in rows]
        nonempty = [row for row in nonempty if row]
        if nonempty:
            text = "\n".join(" | ".join(str(cell).strip() for cell in row) for row in nonempty)
            blocks.append(ParsedBlock(text, metadata={"sheet": sheet.title, "table_html": [_table_html(nonempty)], "anchor_type": "sheet"}))
    return ParsedDocument(source.stem, "\n\n".join(f"[工作表 {block.metadata['sheet']}]\n{block.text}" for block in blocks), "xlsx", tuple(blocks))


def _parse_legacy_workbook(source: Path) -> ParsedDocument:
    try:
        import xlrd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise _missing("xlrd", ".xls") from exc
    workbook = xlrd.open_workbook(str(source), on_demand=True)
    blocks = []
    for sheet in workbook.sheets():
        rows = []
        for row_index in range(sheet.nrows):
            row = [sheet.cell_value(row_index, column) for column in range(sheet.ncols)]
            compact = [cell for cell in row if str(cell).strip()]
            if compact:
                rows.append(compact)
        if rows:
            text = "\n".join(" | ".join(str(cell).strip() for cell in row) for row in rows)
            blocks.append(ParsedBlock(text, metadata={"sheet": sheet.name, "table_html": [_table_html(rows)], "anchor_type": "sheet"}))
    workbook.release_resources()
    return ParsedDocument(source.stem, "\n\n".join(f"[工作表 {block.metadata['sheet']}]\n{block.text}" for block in blocks), "xls", tuple(blocks))


def parse_path(path: str | Path, *, enable_ocr: bool = False, parser_backend: str = "native") -> ParsedDocument:
    source = Path(path)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"文档不存在：{source}")
    suffix = source.suffix.lower()
    if suffix in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mp3", ".m4a", ".wav", ".flac"}:
        return _parse_media(source)
    if suffix in {".srt", ".vtt"}:
        return _parse_subtitles(source)
    if suffix in {".txt", ".md", ".markdown", ".csv", ".json"}:
        content = source.read_text(encoding="utf-8")
        return ParsedDocument(source.stem, content, suffix.lstrip("."), (ParsedBlock(content, metadata={"anchor_type": "text"}),))
    if suffix in {".html", ".htm"}:
        extractor = _TextExtractor()
        extractor.feed(source.read_text(encoding="utf-8", errors="replace"))
        content = extractor.text
        if not content.strip():
            raise ValueError(f"HTML 未提取到可索引正文：{source.name}")
        return ParsedDocument(source.stem, content, "html", (ParsedBlock(content),))
    if suffix == ".pdf":
        if parser_backend == "deepdoc":
            return _parse_pdf_deepdoc(source)
        if parser_backend != "native":
            raise ValueError(f"未知 PDF parser：{parser_backend}")
        return _parse_pdf(source, enable_ocr=enable_ocr)
    if suffix == ".docx":
        return _parse_docx(source)
    if suffix == ".pptx":
        return _parse_pptx(source)
    if suffix in {".xlsx", ".xlsm"}:
        return _parse_workbook(source)
    if suffix == ".xls":
        return _parse_legacy_workbook(source)
    raise ValueError(f"暂不支持的文档类型：{suffix or '无扩展名'}")
