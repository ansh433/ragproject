from pathlib import Path

import pytest

from core.models import DocumentChunk
from scripts.ingest import collect_input_files, ingest_to_chroma


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.chunks.extend(chunks)


def test_collect_input_files_recursively_filters_and_sorts(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    nested_dir = docs_dir / "nested"
    nested_dir.mkdir(parents=True)
    markdown_file = nested_dir / "guide.md"
    text_file = docs_dir / "notes.txt"
    ignored_file = docs_dir / "image.png"

    markdown_file.write_text("# Guide", encoding="utf-8")
    text_file.write_text("Notes", encoding="utf-8")
    ignored_file.write_text("not indexed", encoding="utf-8")

    files = collect_input_files([docs_dir])

    assert files == sorted([markdown_file.resolve(), text_file.resolve()])


def test_collect_input_files_rejects_unsupported_explicit_file(
    tmp_path: Path,
) -> None:
    pdf_file = tmp_path / "guide.pdf"
    pdf_file.write_text("not supported yet", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        collect_input_files([pdf_file])


def test_ingest_to_chroma_writes_processed_files_and_upserts_chunks(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    processed_dir = tmp_path / "processed"
    docs_dir.mkdir()
    (docs_dir / "intro.md").write_text(
        "# Intro\n\n## Install\nInstall FastAPI with pip.",
        encoding="utf-8",
    )
    vector_store = FakeVectorStore()

    documents, chunks = ingest_to_chroma(
        [docs_dir],
        collection_name="fastapi",
        processed_dir=processed_dir,
        index_dir=tmp_path / "index",
        chunk_size=200,
        chunk_overlap=0,
        vector_store=vector_store,
    )

    assert len(documents) == 1
    assert chunks == vector_store.chunks
    assert chunks[0].collection_name == "fastapi"
    assert chunks[0].contextual_text.startswith("Intro > Install:")
    assert (processed_dir / "documents.jsonl").exists()
    assert (processed_dir / "chunks.jsonl").exists()
