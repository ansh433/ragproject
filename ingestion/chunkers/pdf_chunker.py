"""Page-aware chunking for PDF filings.

Every chunk carries ``page_start`` / ``page_end`` (zero-indexed, inclusive) so
retrieval ground truth can be computed from pages instead of chunk ids.

Strategies:
- ``recursive``  the existing character-based recursive splitter over the whole
                 document (chunks may span a page break).
- ``page``       one chunk per non-empty page.
- ``section``    split at 10-K/10-Q/8-K "Item N." headings, then recursively
                 within each section; the section heading goes into
                 contextual_text.

Prefixes (what gets embedded / BM25-indexed via contextual_text):
- ``title``   existing context labeler: "<doc title>: <chunk>" (baseline).
- ``none``    the chunk text alone.
- ``filing``  "<Company> · <filing type> · FY<year> · page <n>: <chunk>".
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal

from core.models import DocumentChunk, Metadata, SourceDocument
from ingestion.chunkers.recursive_chunker import split_text
from ingestion.enrichers.context_labeler import apply_context_labels
from ingestion.enrichers.metadata_tagger import build_chunk_metadata

ChunkStrategy = Literal["recursive", "page", "section"]
PrefixMode = Literal["title", "none", "filing"]

DOC_TYPE_LABELS = {
    "10k": "10-K annual report",
    "10q": "10-Q quarterly report",
    "8k": "8-K current report",
    "earnings": "earnings release",
    "10k_annualreport": "annual report",
}

SECTION_HEADING = re.compile(
    r"^[ \t]*(?:PART\s+[IV]+[ ,.\-–—]*)?ITEM[ \t]+(\d{1,2}[A-C]?(?:\.\d{2})?)\b\.?[ \t]*[:.\-–—]?[ \t]*(.{0,100})$",
    re.IGNORECASE | re.MULTILINE,
)
_PROBE_TOKENS = 12
_WINDOW_SLACK = 200  # whitespace the splitter may drop between chunks


@dataclass(frozen=True)
class FilingInfo:
    doc_name: str
    company: str
    doc_type: str
    year: int


@dataclass
class ChunkingStats:
    unlocated: int = 0
    duplicates: int = 0


def chunk_filing(
    document: SourceDocument,
    page_offsets: list[int],
    filing: FilingInfo,
    *,
    strategy: ChunkStrategy = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    prefix: PrefixMode = "title",
    embedding_model: str | None = None,
    stats: ChunkingStats | None = None,
) -> list[DocumentChunk]:
    stats = stats if stats is not None else ChunkingStats()
    pieces = _pieces(document.text, page_offsets, strategy, chunk_size, chunk_overlap, stats)

    chunks: list[DocumentChunk] = []
    seen: set[str] = set()
    for text, start, end, section in pieces:
        page_start = page_for_offset(page_offsets, start)
        page_end = max(page_start, page_for_offset(page_offsets, max(start, end - 1)))
        metadata: Metadata = {
            **build_chunk_metadata(document=document, chunk_index=len(chunks)),
            "doc_name": filing.doc_name,
            "company": filing.company,
            "doc_type": filing.doc_type,
            "year": filing.year,
            "page_start": page_start,
            "page_end": page_end,
        }
        if section:
            metadata["item_section"] = section

        chunk = DocumentChunk.from_document(
            document=document,
            text=text,
            chunk_index=len(chunks),
            contextual_text=text,
            embedding_model=embedding_model,
            metadata=metadata,
        )
        if chunk.chunk_id in seen:
            stats.duplicates += 1
            continue
        seen.add(chunk.chunk_id)
        chunks.append(chunk)

    return _apply_prefix(document, chunks, filing, prefix=prefix)


# ------------------------------------------------------------------ pieces


def _pieces(
    text: str,
    offsets: list[int],
    strategy: ChunkStrategy,
    chunk_size: int,
    chunk_overlap: int,
    stats: ChunkingStats,
) -> list[tuple[str, int, int, str | None]]:
    if not offsets:
        return []
    if strategy == "page":
        ends = offsets[1:] + [len(text)]
        return [
            (text[start:end].strip(), start, end, None)
            for start, end in zip(offsets, ends, strict=True)
            if text[start:end].strip()
        ]

    if strategy == "recursive":
        return [
            (chunk, start, end, None)
            for chunk, (start, end) in _split_located(
                text, 0, chunk_size=chunk_size, chunk_overlap=chunk_overlap, stats=stats
            )
        ]

    if strategy == "section":
        pieces: list[tuple[str, int, int, str | None]] = []
        for section_start, section_end, heading in split_sections(text, min_chars=chunk_size // 4):
            section_text = text[section_start:section_end]
            for chunk, (start, end) in _split_located(
                section_text,
                section_start,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                stats=stats,
            ):
                pieces.append((chunk, start, end, heading))
        return pieces

    raise ValueError(f"Unknown chunk strategy '{strategy}'")


def _split_located(
    text: str,
    base_offset: int,
    *,
    chunk_size: int,
    chunk_overlap: int,
    stats: ChunkingStats,
) -> list[tuple[str, tuple[int, int]]]:
    chunks = split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    spans = locate_spans(text, chunks, stats=stats)
    return [
        (chunk, (start + base_offset, end + base_offset))
        for chunk, (start, end) in zip(chunks, spans, strict=True)
    ]


def locate_spans(
    text: str,
    chunks: list[str],
    *,
    stats: ChunkingStats | None = None,
) -> list[tuple[int, int]]:
    """Character span of each chunk in ``text``; chunks are in document order.

    Consecutive chunks overlap or touch, so chunk i+1 must start between the
    start and (about) the end of chunk i; searching only that window stops a
    paragraph that is repeated later in a filing from pulling the span away.
    The recursive splitter can drop whitespace (e.g. one newline of a page
    break), so when there is no exact match the first and last tokens are
    matched with flexible whitespace.
    """
    spans: list[tuple[int, int]] = []
    floor = 0
    previous_end = 0
    for chunk in chunks:
        window_end = min(len(text), previous_end + _WINDOW_SLACK + len(chunk))
        start = text.find(chunk, floor, window_end)
        if start != -1:
            end = start + len(chunk)
        else:
            located = _flexible_span(text, chunk, floor, previous_end + _WINDOW_SLACK)
            if located is None:
                if stats is not None:
                    stats.unlocated += 1
                located = (previous_end, min(len(text), previous_end + len(chunk)))
            start, end = located
        spans.append((start, end))
        floor = start
        previous_end = max(previous_end, end)
    return spans


def _flex_pattern(tokens: list[str]) -> re.Pattern[str]:
    return re.compile(r"\s+".join(re.escape(token) for token in tokens))


def _flexible_span(text: str, chunk: str, floor: int, latest_start: int) -> tuple[int, int] | None:
    tokens = chunk.split()
    if not tokens:
        return None
    head = _flex_pattern(tokens[:_PROBE_TOKENS]).search(text, floor, latest_start + len(chunk))
    if head is None or head.start() > latest_start:
        return None
    start = head.start()
    tail_pattern = _flex_pattern(tokens[-_PROBE_TOKENS:])
    window_end = start + 2 * len(chunk) + _WINDOW_SLACK
    for match in tail_pattern.finditer(text, start, window_end):
        if match.end() - start >= 0.9 * len(chunk.strip()) or len(tokens) <= _PROBE_TOKENS:
            return start, match.end()
    return None


def page_for_offset(page_offsets: list[int], offset: int) -> int:
    return max(0, bisect_right(page_offsets, offset) - 1)


def split_sections(text: str, *, min_chars: int = 200) -> list[tuple[int, int, str | None]]:
    """(start, end, heading) for each "Item N." section; tiny sections (e.g. table
    of contents lines) are merged into the following section."""
    matches = list(SECTION_HEADING.finditer(text))
    boundaries: list[tuple[int, str | None]] = [(0, None)]
    for match in matches:
        heading = f"Item {match.group(1).upper()}. {match.group(2).strip()}".strip().rstrip(".")
        boundaries.append((match.start(), heading))

    raw: list[tuple[int, int, str | None]] = []
    for index, (start, heading) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        if end > start:
            raw.append((start, end, heading))

    merged: list[tuple[int, int, str | None]] = []
    pending_start: int | None = None
    for start, end, heading in raw:
        begin = pending_start if pending_start is not None else start
        if end - begin < min_chars and (start, end, heading) != raw[-1]:
            pending_start = begin
            continue
        merged.append((begin, end, heading))
        pending_start = None
    return merged or [(0, len(text), None)]


# ------------------------------------------------------------------ prefix


def filing_prefix(filing: FilingInfo, page_start: int) -> str:
    doc_type = DOC_TYPE_LABELS.get(filing.doc_type, filing.doc_type)
    return f"{filing.company} · {doc_type} · FY{filing.year} · page {page_start + 1}"


def _apply_prefix(
    document: SourceDocument,
    chunks: list[DocumentChunk],
    filing: FilingInfo,
    *,
    prefix: PrefixMode,
) -> list[DocumentChunk]:
    if prefix == "title":
        labeled = apply_context_labels(document, chunks)
        return [_with_section(chunk) for chunk in labeled]

    result: list[DocumentChunk] = []
    for chunk in chunks:
        parts: list[str] = []
        if prefix == "filing":
            parts.append(filing_prefix(filing, int(chunk.metadata["page_start"])))
        elif prefix != "none":
            raise ValueError(f"Unknown prefix mode '{prefix}'")
        section = chunk.metadata.get("item_section")
        if isinstance(section, str) and section:
            parts.append(section)
        label = " > ".join(parts)
        contextual = f"{label}: {chunk.text}" if label else chunk.text
        result.append(chunk.model_copy(update={"contextual_text": contextual}))
    return result


def _with_section(chunk: DocumentChunk) -> DocumentChunk:
    # apply_context_labels overwrites "section" with the title; restore the Item heading.
    section = chunk.metadata.get("item_section")
    if not section:
        return chunk
    return chunk.model_copy(
        update={"contextual_text": chunk.contextual_text.replace(": ", f" > {section}: ", 1)}
    )
