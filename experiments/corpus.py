"""Corpus parsing (cached per parse config) and chunk building (per chunk config)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from config.experiment import ParseConfig, RAGConfig
from config.settings import PROCESSED_DATA_DIR
from core.models import DocumentChunk
from eval.financebench import FINANCEBENCH_DIR, DocInfo, list_pdfs, load_doc_info
from ingestion.chunkers.pdf_chunker import ChunkingStats, FilingInfo, chunk_filing
from ingestion.loaders.pdf_loader import pages_to_document, parse_pdf_pages

logger = logging.getLogger(__name__)

PARSED_DIR = PROCESSED_DATA_DIR / "parsed"
COLLECTION_NAME = "financebench"


def parse_key(parse: ParseConfig) -> str:
    payload = json.dumps(parse.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def parse_cache_dir(parse: ParseConfig, root: Path = PARSED_DIR) -> Path:
    return root / parse_key(parse)


@dataclass
class ParsedDoc:
    doc_name: str
    pages: list[str]
    parser: str
    fallback_used: bool
    errors: list[str]


def _parse_one(args: tuple[str, str, str, str]) -> str:
    pdf_path, parser, tables, out_path = args
    parsed = parse_pdf_pages(pdf_path, parser=parser, tables=tables)  # type: ignore[arg-type]
    record = ParsedDoc(
        doc_name=Path(pdf_path).stem,
        pages=parsed.pages,
        parser=parsed.parser,
        fallback_used=parsed.fallback_used,
        errors=parsed.errors,
    )
    tmp = Path(out_path).with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(record)), encoding="utf-8")
    tmp.replace(out_path)
    return record.doc_name


def missing_parses(parse: ParseConfig, pdfs: list[Path], root: Path = PARSED_DIR) -> list[Path]:
    cache = parse_cache_dir(parse, root)
    return [pdf for pdf in pdfs if not (cache / f"{pdf.stem}.json").exists()]


def ensure_parsed(
    parse: ParseConfig,
    *,
    pdfs: list[Path] | None = None,
    root: Path = PARSED_DIR,
    workers: int | None = None,
    log=print,
) -> Path:
    """Parse every PDF not yet in the cache, in parallel. Returns the cache dir."""
    pdfs = pdfs if pdfs is not None else list_pdfs()
    cache = parse_cache_dir(parse, root)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "parse_config.json").write_text(parse.model_dump_json(), encoding="utf-8")

    todo = missing_parses(parse, pdfs, root)
    if not todo:
        return cache
    log(f"parsing {len(todo)} PDFs with {parse.parser}/{parse.tables} -> {cache}")
    jobs = [(str(pdf), parse.parser, parse.tables, str(cache / f"{pdf.stem}.json")) for pdf in todo]
    workers = workers or max(1, (os.cpu_count() or 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, name in enumerate(pool.map(_parse_one, jobs, chunksize=1), start=1):
            if done % 25 == 0 or done == len(jobs):
                log(f"  parsed {done}/{len(jobs)} ({name})")
    return cache


def load_parsed(parse: ParseConfig, doc_name: str, root: Path = PARSED_DIR) -> ParsedDoc:
    data = json.loads((parse_cache_dir(parse, root) / f"{doc_name}.json").read_text(encoding="utf-8"))
    return ParsedDoc(**data)


def build_chunks(
    config: RAGConfig,
    *,
    pdfs: list[Path] | None = None,
    doc_info: dict[str, DocInfo] | None = None,
    root: Path = PARSED_DIR,
) -> tuple[list[DocumentChunk], dict[str, int]]:
    """Chunk every parsed PDF under ``config``; returns chunks and build stats."""
    pdfs = pdfs if pdfs is not None else list_pdfs()
    doc_info = doc_info if doc_info is not None else load_doc_info()
    stats = ChunkingStats()
    chunks: list[DocumentChunk] = []
    pages = 0
    fallbacks = 0

    for pdf in pdfs:
        parsed = load_parsed(config.parse, pdf.stem, root)
        info = doc_info[pdf.stem]
        pages += len(parsed.pages)
        fallbacks += int(parsed.fallback_used)
        document, offsets = pages_to_document(
            pages=parsed.pages,
            source=f"financebench/pdfs/{pdf.name}",
            title=pdf.stem,
            collection_name=COLLECTION_NAME,
            metadata={"file_name": pdf.name, "parser_used": parsed.parser},
        )
        chunks.extend(
            chunk_filing(
                document,
                offsets,
                FilingInfo(doc_name=pdf.stem, company=info.company, doc_type=info.doc_type, year=info.year),
                strategy=config.chunk.strategy,
                chunk_size=config.chunk.size,
                chunk_overlap=config.chunk.overlap,
                prefix=config.chunk.prefix,
                embedding_model=config.embed.model,
                stats=stats,
            )
        )

    return chunks, {
        "documents": len(pdfs),
        "pages": pages,
        "chunks": len(chunks),
        "parse_fallbacks": fallbacks,
        "unlocated_chunks": stats.unlocated,
        "duplicate_chunks_dropped": stats.duplicates,
    }


__all__ = [
    "COLLECTION_NAME",
    "FINANCEBENCH_DIR",
    "build_chunks",
    "ensure_parsed",
    "load_parsed",
    "missing_parses",
    "parse_cache_dir",
    "parse_key",
]
