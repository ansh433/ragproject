from pathlib import Path

from core.enums import SourceType
from core.models import DocumentChunk, SourceDocument
from ingestion.pipeline import chunk_document
from retrieval.vector_store import ChromaVectorStore


class FakeEmbeddingClient:
    model_name = "fake-embedding"

    def __init__(self) -> None:
        self.document_texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts.extend(texts)
        return [_fake_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return _fake_vector(text)


def test_vector_store_queries_retrieval_candidates(tmp_path: Path) -> None:
    embedder = FakeEmbeddingClient()
    store = ChromaVectorStore(index_dir=tmp_path, embedding_client=embedder)
    chunks = _chunks()

    store.upsert_chunks(chunks)
    candidates = store.query("refund timing", collection_name="demo", top_k=2)

    assert len(candidates) == 2
    assert candidates[0].rank == 1
    assert candidates[0].retrieval_method.value == "vector"
    assert "Refunds" in candidates[0].chunk.contextual_text
    assert candidates[0].chunk.text.startswith("# Payments")
    assert candidates[0].chunk.metadata["embedding_model"] == "fake-embedding"
    assert embedder.document_texts[:2] == [chunk.contextual_text for chunk in chunks]


def test_vector_store_deletes_by_document_id(tmp_path: Path) -> None:
    store = ChromaVectorStore(index_dir=tmp_path, embedding_client=FakeEmbeddingClient())
    first_document_chunks = _chunks(source_name="payments")
    second_document_chunks = _chunks(source_name="support")
    chunks = [*first_document_chunks, *second_document_chunks]

    store.upsert_chunks(chunks)
    assert store.count(collection_name="demo") == 4

    store.delete_document(
        document_id=first_document_chunks[0].document_id,
        collection_name=first_document_chunks[0].collection_name,
    )

    assert store.count(collection_name="demo") == 2


def test_vector_store_scopes_by_collection_name(tmp_path: Path) -> None:
    store = ChromaVectorStore(index_dir=tmp_path, embedding_client=FakeEmbeddingClient())
    demo_chunks = _chunks(collection_name="demo")
    other_chunks = _chunks(collection_name="other")

    store.upsert_chunks([*demo_chunks, *other_chunks])

    assert store.count(collection_name="demo") == 2
    assert store.count(collection_name="other") == 2


def _chunks(
    collection_name: str = "demo",
    source_name: str = "payments",
) -> list[DocumentChunk]:
    document = SourceDocument.from_text(
        source=f"memory://{collection_name}/{source_name}.md",
        text=(
            "# Payments\n\n"
            "## Refunds\n"
            "Refunds usually take five days.\n\n"
            "## Disputes\n"
            "Disputes require evidence."
        ),
        collection_name=collection_name,
        source_type=SourceType.MARKDOWN,
        title="Payments",
    )
    return chunk_document(
        document,
        chunk_size=70,
        chunk_overlap=0,
        embedding_model="stale-model",
    )


def _fake_vector(text: str) -> list[float]:
    normalized = text.lower()
    if "refund" in normalized:
        return [1.0, 0.0, 0.0]
    if "dispute" in normalized:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]
