"""Deterministic chunking that preserves offsets and lightweight headings."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkDraft:
    ordinal: int
    text: str
    start_char: int
    end_char: int
    heading: str = ""
    page: int | None = None


_HEADING = re.compile(r"(?m)^\s*(?:#{1,6}\s+|第[一二三四五六七八九十\d]+[章节条])(?P<title>[^\n]{1,120})")


def _nearest_heading(text: str, position: int) -> str:
    result = ""
    for match in _HEADING.finditer(text):
        if match.start() > position:
            break
        result = match.group("title").strip()
    return result


def chunk_text(text: str, *, chunk_size: int, overlap: int) -> list[ChunkDraft]:
    """Split at paragraph/sentence boundaries while retaining source character offsets."""

    clean = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not clean:
        return []
    chunks: list[ChunkDraft] = []
    cursor = 0
    ordinal = 0
    text_length = len(clean)
    while cursor < text_length:
        stop = min(text_length, cursor + chunk_size)
        if stop < text_length:
            boundary = max(
                clean.rfind("\n\n", cursor + max(80, chunk_size // 3), stop),
                clean.rfind("。", cursor + max(80, chunk_size // 3), stop),
                clean.rfind(". ", cursor + max(80, chunk_size // 3), stop),
            )
            if boundary > cursor:
                stop = boundary + (1 if clean[boundary] == "。" else 0)
        part = clean[cursor:stop].strip()
        if part:
            start = cursor + len(clean[cursor:stop]) - len(clean[cursor:stop].lstrip())
            end = start + len(part)
            chunks.append(
                ChunkDraft(
                    ordinal=ordinal,
                    text=part,
                    start_char=start,
                    end_char=end,
                    heading=_nearest_heading(clean, start),
                )
            )
            ordinal += 1
        if stop >= text_length:
            break
        cursor = max(stop - overlap, cursor + 1)
    return chunks
