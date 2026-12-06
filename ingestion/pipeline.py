import json
from pathlib import Path
from typing import Iterable

from config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    EMBEDDING_MODEL,
    PROCESSED_DATA_DIR,
)
from core.models import DocumentChunk, SourceDocument
from ingestion.chunkers.recursive_chunker import split_text
from ingestion.enrichers.context_labeler import apply_context_labels
from ingestion.enrichers.metadata_tagger import build_chunk_metadata
from ingestion.loaders.markdown_loader import load_markdown_or_text

CHUNKS_FILE_NAME = "chunks.jsonl"
DOCUMENTS_FILE_NAME = "documents.jsonl"


def ingest_files(
    paths: Iterable[str | Path],
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    processed_dir: str | Path = PROCESSED_DATA_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    embedding_model: str = EMBEDDING_MODEL,
) -> tuple[list[SourceDocument], list[DocumentChunk]]:
    documents = [
        load_markdown_or_text(path, collection_name=collection_name)
        for path in paths
    ]
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        )
    ]

    write_ingestion_outputs(documents, chunks, processed_dir=processed_dir)
    return documents, chunks


def chunk_document(
    document: SourceDocument,
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[DocumentChunk]:
    chunk_texts = split_text(
        document.text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    for chunk_index, text in enumerate(chunk_texts):
        chunks.append(
            DocumentChunk.from_document(
                document=document,
                text=text,
                contextual_text=text,
                chunk_index=chunk_index,
                embedding_model=embedding_model,
                metadata=build_chunk_metadata(document=document, chunk_index=chunk_index),
            )
        )

    return apply_context_labels(document, chunks)


def write_ingestion_outputs(
    documents: list[SourceDocument],
    chunks: list[DocumentChunk],
    *,
    processed_dir: str | Path = PROCESSED_DATA_DIR,
) -> None:
    output_dir = Path(processed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(
        output_dir / DOCUMENTS_FILE_NAME,
        [_document_manifest(document) for document in documents],
    )
    _write_jsonl(
        output_dir / CHUNKS_FILE_NAME,
        [chunk.model_dump(mode="json") for chunk in chunks],
    )


def _document_manifest(document: SourceDocument) -> dict[str, object]:
    return {
        "document_id": document.document_id,
        "content_hash": document.content_hash,
        "collection_name": document.collection_name,
        "source": document.source,
        "source_type": document.source_type.value,
        "title": document.title,
        "metadata": document.metadata,
    }


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
