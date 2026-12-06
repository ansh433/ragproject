import re
from dataclasses import dataclass

from core.enums import SourceType
from core.models import DocumentChunk, SourceDocument
from ingestion.enrichers.metadata_tagger import add_section_metadata

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
SECTION_SEPARATOR = " > "


@dataclass(frozen=True)
class _HeadingInterval:
    start: int
    end: int
    path: tuple[str, ...]


def apply_context_labels(
    document: SourceDocument,
    chunks: list[DocumentChunk],
) -> list[DocumentChunk]:
    intervals = (
        _markdown_heading_intervals(document)
        if document.source_type == SourceType.MARKDOWN
        else []
    )
    chunk_spans = _locate_chunk_spans(document.text, chunks)

    labeled_chunks: list[DocumentChunk] = []
    for chunk, span in zip(chunks, chunk_spans, strict=True):
        section_path = _best_section_path(
            document=document,
            intervals=intervals,
            chunk_start=span[0],
            chunk_end=span[1],
        )
        labeled_chunks.append(_apply_label(chunk, section_path=section_path))

    return labeled_chunks


def _apply_label(chunk: DocumentChunk, *, section_path: str | None) -> DocumentChunk:
    contextual_text = chunk.text
    if section_path is not None:
        contextual_text = f"{section_path}: {chunk.text}"

    return chunk.model_copy(
        update={
            "contextual_text": contextual_text,
            "metadata": add_section_metadata(chunk.metadata, section_path=section_path),
        }
    )


def _best_section_path(
    *,
    document: SourceDocument,
    intervals: list[_HeadingInterval],
    chunk_start: int,
    chunk_end: int,
) -> str | None:
    best_interval = _max_overlap_interval(
        intervals=intervals,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
    )
    path = best_interval.path if best_interval is not None else ()
    path = _with_document_title(document.title, path)

    if not path:
        return None

    return SECTION_SEPARATOR.join(path)


def _markdown_heading_intervals(document: SourceDocument) -> list[_HeadingInterval]:
    matches = list(HEADING_PATTERN.finditer(document.text))
    if not matches:
        return []

    stack: list[tuple[int, str]] = []
    intervals: list[_HeadingInterval] = []

    for index, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        stack = [(stack_level, title) for stack_level, title in stack if stack_level < level]
        stack.append((level, heading))

        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(document.text)
        intervals.append(
            _HeadingInterval(
                start=start,
                end=end,
                path=tuple(title for _, title in stack),
            )
        )

    return intervals


def _locate_chunk_spans(
    document_text: str,
    chunks: list[DocumentChunk],
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0

    for chunk in chunks:
        needle = chunk.text.strip()
        start = document_text.find(needle, cursor)
        if start == -1:
            start = document_text.find(needle)
        if start == -1:
            start = cursor

        end = start + len(needle)
        spans.append((start, end))
        cursor = max(cursor, start + 1)

    return spans


def _max_overlap_interval(
    *,
    intervals: list[_HeadingInterval],
    chunk_start: int,
    chunk_end: int,
) -> _HeadingInterval | None:
    best_interval: _HeadingInterval | None = None
    best_overlap = 0

    for interval in intervals:
        overlap = max(0, min(chunk_end, interval.end) - max(chunk_start, interval.start))
        if overlap > best_overlap:
            best_interval = interval
            best_overlap = overlap

    return best_interval


def _with_document_title(
    title: str | None,
    path: tuple[str, ...],
) -> tuple[str, ...]:
    if title is None or not title.strip():
        return path
    if path and _normalize_label(path[0]) == _normalize_label(title):
        return path

    return (title, *path)


def _normalize_label(value: str) -> str:
    return " ".join(value.casefold().split())
