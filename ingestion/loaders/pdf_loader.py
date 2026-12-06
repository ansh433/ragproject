"""PDF loading with page-level text.

Pages are ZERO-indexed: ``pages[i]`` is the text of the i-th page of the PDF,
which is the same convention FinanceBench uses for ``evidence_page_num``.

Parsers:
- ``pypdf``       fast text extraction (baseline).
- ``pdfplumber``  layout-aware text; supports two table modes:
    - ``inline``    tables come out as the flowing text pdfplumber extracts.
    - ``markdown``  tables are detected, removed from the text flow and
                    re-inserted at their vertical position as Markdown tables.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from config.settings import DEFAULT_COLLECTION_NAME
from core.enums import SourceType
from core.models import Metadata, SourceDocument

ParserName = Literal["pypdf", "pdfplumber"]
TableMode = Literal["inline", "markdown"]

PAGE_SEPARATOR = "\n\n"

logger = logging.getLogger(__name__)


@dataclass
class ParsedPdf:
    pages: list[str]
    parser: str
    fallback_used: bool = False
    errors: list[str] = field(default_factory=list)


def parse_pdf_pages(
    path: str | Path,
    *,
    parser: ParserName = "pypdf",
    tables: TableMode = "inline",
) -> ParsedPdf:
    """Return the text of every page, zero-indexed.

    If the requested parser cannot open the file, the other parser is tried so a
    single malformed filing does not drop out of the corpus. The fallback is
    recorded so it shows up in the index metadata.
    """
    file_path = Path(path)
    try:
        return ParsedPdf(pages=_parse(file_path, parser=parser, tables=tables), parser=parser)
    except Exception as error:  # noqa: BLE001 - malformed PDFs raise many types
        fallback: ParserName = "pdfplumber" if parser == "pypdf" else "pypdf"
        logger.warning("%s failed on %s (%s); falling back to %s", parser, file_path.name, error, fallback)
        try:
            pages = _parse(file_path, parser=fallback, tables="inline")
        except Exception as second:  # noqa: BLE001
            # e.g. truncated files: keep the document in the manifest with no pages
            logger.warning("%s also failed on %s (%s); skipping its text", fallback, file_path.name, second)
            return ParsedPdf(
                pages=[],
                parser="unreadable",
                fallback_used=True,
                errors=[f"{parser}: {error}", f"{fallback}: {second}"],
            )
        return ParsedPdf(
            pages=pages,
            parser=fallback,
            fallback_used=True,
            errors=[f"{parser}: {error}"],
        )


def _parse(path: Path, *, parser: ParserName, tables: TableMode) -> list[str]:
    if parser == "pypdf":
        return _parse_pypdf(path)
    if parser == "pdfplumber":
        return _parse_pdfplumber(path, tables=tables)
    raise ValueError(f"Unknown parser '{parser}'")


def _parse_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(path))
    return [_clean(page.extract_text() or "") for page in reader.pages]


def _parse_pdfplumber(path: Path, *, tables: TableMode) -> list[str]:
    import pdfplumber

    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            if tables == "markdown":
                text = _pdfplumber_page_with_markdown_tables(page)
            else:
                text = page.extract_text() or ""
            pages.append(_clean(text))
            page.flush_cache()
    return pages


def _pdfplumber_page_with_markdown_tables(page) -> str:
    found_tables = [table for table in page.find_tables() if _table_has_content(table)]
    if not found_tables:
        return page.extract_text() or ""

    boxes = [table.bbox for table in found_tables]

    def outside_tables(obj: dict) -> bool:
        if obj.get("object_type") != "char":
            return True
        center_x = (obj["x0"] + obj["x1"]) / 2
        center_y = (obj["top"] + obj["bottom"]) / 2
        return not any(
            x0 <= center_x <= x1 and top <= center_y <= bottom
            for x0, top, x1, bottom in boxes
        )

    blocks: list[tuple[float, str]] = [
        (line["top"], line["text"])
        for line in page.filter(outside_tables).extract_text_lines()
    ]
    for table in found_tables:
        markdown = table_to_markdown(table.extract())
        if markdown:
            blocks.append((table.bbox[1], markdown))

    blocks.sort(key=lambda block: block[0])
    return "\n".join(text for _, text in blocks)


def _table_has_content(table) -> bool:
    try:
        rows = table.extract()
    except Exception:  # noqa: BLE001
        return False
    return any(cell and str(cell).strip() for row in rows for cell in row)


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Render a pdfplumber table as GitHub-style Markdown.

    Empty rows and columns are dropped (10-K tables use many spacer columns).
    """
    cleaned = [
        [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
        for row in rows
    ]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return ""

    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    keep = [index for index in range(width) if any(row[index] for row in cleaned)]
    cleaned = [[row[index] for index in keep] for row in cleaned]
    if not keep:
        return ""

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"

    header, *body = cleaned
    output = [line(header), "| " + " | ".join("---" for _ in keep) + " |"]
    output.extend(line(row) for row in body)
    return "\n".join(output)


def _clean(text: str) -> str:
    # Keep line structure; drop NULs and trailing spaces that bloat chunks.
    lines = [line.rstrip() for line in text.replace("\x00", "").splitlines()]
    return "\n".join(lines).strip()


def pages_to_document(
    *,
    pages: list[str],
    source: str,
    title: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    metadata: Metadata | None = None,
) -> tuple[SourceDocument, list[int]]:
    """Join pages into one SourceDocument; return it with each page's start offset."""
    offsets: list[int] = []
    parts: list[str] = []
    cursor = 0
    for index, page in enumerate(pages):
        if index:
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)
        offsets.append(cursor)
        parts.append(page)
        cursor += len(page)

    document = SourceDocument.from_text(
        source=source,
        text="".join(parts),
        collection_name=collection_name,
        source_type=SourceType.PDF,
        title=title,
        metadata={"page_count": len(pages), **(metadata or {})},
    )
    return document, offsets
