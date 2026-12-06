from core.enums import SourceType
from core.models import SourceDocument
from ingestion.pipeline import chunk_document


def test_markdown_chunks_get_heading_context_without_changing_text() -> None:
    document = SourceDocument.from_text(
        source="memory://payments.md",
        text="# Payments\n\n## Refunds\nRefunds usually take five days.",
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title="Payments",
    )

    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=0,
        embedding_model="test-embedding",
    )

    assert len(chunks) == 1
    assert chunks[0].text == "# Payments\n\n## Refunds\nRefunds usually take five days."
    assert chunks[0].contextual_text == (
        "Payments > Refunds: "
        "# Payments\n\n## Refunds\nRefunds usually take five days."
    )
    assert chunks[0].metadata["section_path"] == "Payments > Refunds"
    assert chunks[0].metadata["section"] == "Refunds"
    assert chunks[0].metadata["embedding_model"] == "test-embedding"


def test_text_chunks_use_document_title_as_context() -> None:
    document = SourceDocument.from_text(
        source="memory://notes.txt",
        text="Plain text works too. It has no markdown headings.",
        collection_name="demo",
        source_type=SourceType.TEXT,
        title="notes",
    )

    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=0,
        embedding_model="test-embedding",
    )

    assert len(chunks) == 1
    assert chunks[0].contextual_text == (
        "notes: Plain text works too. It has no markdown headings."
    )
    assert chunks[0].metadata["section_path"] == "notes"
    assert chunks[0].metadata["section"] == "notes"


def test_document_title_is_added_when_it_is_not_the_top_heading() -> None:
    document = SourceDocument.from_text(
        source="memory://billing.md",
        text="# Payments\n\n## Refunds\nRefunds usually take five days.",
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title="Billing Guide",
    )

    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=0,
        embedding_model="test-embedding",
    )

    assert chunks[0].metadata["section_path"] == "Billing Guide > Payments > Refunds"
