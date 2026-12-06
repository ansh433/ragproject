from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    CHROMA_INDEX_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    PROCESSED_DATA_DIR,
)
from core.models import DocumentChunk, SourceDocument  # noqa: E402
from ingestion.loaders.markdown_loader import SUPPORTED_EXTENSIONS  # noqa: E402
from ingestion.pipeline import ingest_files  # noqa: E402


class ChunkStore(Protocol):
    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        pass


def collect_input_files(inputs: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []

    for input_path in inputs:
        path = Path(input_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        if path.is_dir():
            files.extend(
                child
                for child in path.rglob("*")
                if child.is_file() and _is_supported_file(child)
            )
            continue

        if not _is_supported_file(path):
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. Expected one of: {supported}"
            )

        files.append(path)

    unique_files = {file.resolve() for file in files}
    return sorted(unique_files, key=lambda file: file.as_posix())


def ingest_to_chroma(
    inputs: Sequence[str | Path],
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    processed_dir: str | Path = PROCESSED_DATA_DIR,
    index_dir: str | Path = CHROMA_INDEX_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    vector_store: ChunkStore | None = None,
) -> tuple[list[SourceDocument], list[DocumentChunk]]:
    input_files = collect_input_files(inputs)
    if not input_files:
        raise ValueError("No supported .md or .txt files found in the input paths.")

    documents, chunks = ingest_files(
        input_files,
        collection_name=collection_name,
        processed_dir=processed_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    store = vector_store
    if store is None:
        from retrieval.vector_store import ChromaVectorStore

        store = ChromaVectorStore(index_dir=index_dir)

    store.upsert_chunks(chunks)
    return documents, chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest markdown/text files and index their chunks in Chroma."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Files or directories to ingest. Directories are scanned recursively.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Chroma collection name. Defaults to '{DEFAULT_COLLECTION_NAME}'.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory for documents.jsonl and chunks.jsonl.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=CHROMA_INDEX_DIR,
        help="Directory for the persisted Chroma index.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help=f"Maximum chunk size in characters. Defaults to {CHUNK_SIZE}.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=CHUNK_OVERLAP,
        help=f"Chunk overlap in characters. Defaults to {CHUNK_OVERLAP}.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    documents, chunks = ingest_to_chroma(
        args.inputs,
        collection_name=args.collection,
        processed_dir=args.processed_dir,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print(
        f"Indexed {len(documents)} documents and {len(chunks)} chunks "
        f"into collection '{args.collection}'."
    )
    print(f"Processed files written to: {Path(args.processed_dir).resolve()}")
    print(f"Chroma index written to: {Path(args.index_dir).resolve()}")
    return 0


def _is_supported_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


if __name__ == "__main__":
    raise SystemExit(main())
