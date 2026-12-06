import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, SourceDocument
from retrieval.bm25 import BM25Retriever, tokenize


def test_bm25_ranks_exact_code_match_first() -> None:
    chunks = [
        _chunk(
            "A card_declined error means the issuer rejected the payment.",
            source="memory://errors.md",
        ),
        _chunk(
            "Refunds usually take five to ten business days.",
            source="memory://refunds.md",
        ),
    ]
    retriever = BM25Retriever(chunks)

    candidates = retriever.query("card_declined", collection_name="demo")

    assert len(candidates) == 1
    assert candidates[0].chunk == chunks[0]
    assert candidates[0].rank == 1
    assert candidates[0].score > 0
    assert candidates[0].retrieval_method == RetrievalMethod.BM25


def test_bm25_preserves_api_like_tokens() -> None:
    chunks = [
        _chunk(
            "Use metadata[order_id] when creating /v1/payment_intents.",
            source="memory://api.md",
        ),
        _chunk(
            "Use idempotency keys to safely retry requests.",
            source="memory://retries.md",
        ),
    ]
    retriever = BM25Retriever(chunks)

    candidates = retriever.query("metadata[order_id] /v1/payment_intents")

    assert candidates[0].chunk == chunks[0]
    assert tokenize("metadata[order_id], error.code. /v1/payment_intents") == [
        "metadata[order_id]",
        "error.code",
        "/v1/payment_intents",
    ]


def test_bm25_filters_by_collection_and_metadata() -> None:
    chunks = [
        _chunk(
            "A card_declined error means the issuer rejected the payment.",
            source="memory://demo/errors.md",
            collection_name="demo",
            metadata={"category": "errors"},
        ),
        _chunk(
            "A card_declined error can appear in another knowledge base.",
            source="memory://other/errors.md",
            collection_name="other",
            metadata={"category": "errors"},
        ),
        _chunk(
            "Payment retries should use idempotency keys.",
            source="memory://demo/retries.md",
            collection_name="demo",
            metadata={"category": "retries"},
        ),
    ]
    retriever = BM25Retriever(chunks)

    candidates = retriever.query(
        "card_declined",
        collection_name="demo",
        where={"category": "errors"},
    )

    assert [candidate.chunk for candidate in candidates] == [chunks[0]]


def test_bm25_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever([], k1=0)

    with pytest.raises(ValueError, match="b"):
        BM25Retriever([], b=1.5)

    with pytest.raises(ValueError, match="top_k"):
        BM25Retriever([]).query("anything", top_k=0)


def _chunk(
    text: str,
    *,
    source: str,
    collection_name: str = "demo",
    metadata: dict[str, str] | None = None,
) -> DocumentChunk:
    document = SourceDocument.from_text(
        source=source,
        text=text,
        collection_name=collection_name,
        source_type=SourceType.MARKDOWN,
        title=source.rsplit("/", maxsplit=1)[-1],
        metadata=metadata,
    )
    return DocumentChunk.from_document(
        document=document,
        text=text,
        contextual_text=text,
        chunk_index=0,
        metadata={
            "source": document.source,
            "source_type": document.source_type.value,
            **(metadata or {}),
        },
    )
