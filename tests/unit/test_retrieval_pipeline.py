import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, RetrievalCandidate, SourceDocument
from retrieval.pipeline import RetrievalPipeline


class FakeRetriever:
    def __init__(self, candidates: list[RetrievalCandidate]) -> None:
        self.candidates = candidates
        self.calls: list[dict[str, object]] = []

    def query(
        self,
        query: str,
        *,
        collection_name: str,
        where: dict[str, object] | None = None,
    ) -> list[RetrievalCandidate]:
        self.calls.append(
            {
                "query": query,
                "collection_name": collection_name,
                "where": where,
            }
        )
        return self.candidates


class FakeReranker:
    def __init__(self, candidates: list[RetrievalCandidate]) -> None:
        self.candidates = candidates
        self.calls: list[dict[str, object]] = []

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_k: int,
    ) -> list[RetrievalCandidate]:
        self.calls.append(
            {
                "query": query,
                "candidates": candidates,
                "top_k": top_k,
            }
        )
        return self.candidates[:top_k]


def test_retrieval_pipeline_returns_retrieval_result() -> None:
    candidates = [
        _candidate("a", score=0.9, rank=1),
        _candidate("b", score=0.7, rank=2),
    ]
    retriever = FakeRetriever(candidates)
    pipeline = RetrievalPipeline(retriever=retriever)

    result = pipeline.query(
        "refund timing",
        collection_name="demo",
        where={"section": "Refunds"},
    )

    assert result.query == "refund timing"
    assert result.candidates == candidates
    assert result.confidence == pytest.approx(0.94)
    assert retriever.calls == [
        {
            "query": "refund timing",
            "collection_name": "demo",
            "where": {"section": "Refunds"},
        }
    ]


def test_retrieval_pipeline_handles_empty_candidates() -> None:
    pipeline = RetrievalPipeline(retriever=FakeRetriever([]))

    result = pipeline.query("unknown", collection_name="demo")

    assert result.query == "unknown"
    assert result.candidates == []
    assert result.confidence == 0.0


def test_retrieval_pipeline_allows_confidence_overrides() -> None:
    candidates = [
        _candidate("a", score=0.9, rank=1, document_key="same"),
        _candidate("b", score=0.7, rank=2, document_key="same"),
    ]
    pipeline = RetrievalPipeline(retriever=FakeRetriever(candidates))

    result = pipeline.query(
        "refund timing",
        collection_name="demo",
        minimum_candidates=2,
        minimum_documents=2,
    )

    assert result.confidence == pytest.approx(0.865)


def test_retrieval_pipeline_reranks_before_scoring_confidence() -> None:
    retrieved_candidates = [
        _candidate("weak", score=0.1, rank=1),
        _candidate("weaker", score=0.1, rank=2),
    ]
    reranked_candidates = [
        _candidate("strong", score=0.9, rank=1, method=RetrievalMethod.RERANKER),
        _candidate("support", score=0.8, rank=2, method=RetrievalMethod.RERANKER),
    ]
    retriever = FakeRetriever(retrieved_candidates)
    reranker = FakeReranker(reranked_candidates)
    pipeline = RetrievalPipeline(retriever=retriever, reranker=reranker)

    result = pipeline.query(
        "refund timing",
        collection_name="demo",
        rerank_top_k=2,
    )

    assert result.candidates == reranked_candidates
    assert result.confidence == pytest.approx(0.94)
    assert reranker.calls == [
        {
            "query": "refund timing",
            "candidates": retrieved_candidates,
            "top_k": 2,
        }
    ]


def _candidate(
    label: str,
    *,
    score: float,
    rank: int,
    document_key: str | None = None,
    method: RetrievalMethod = RetrievalMethod.VECTOR,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk=_chunk(label, document_key=document_key),
        score=score,
        rank=rank,
        retrieval_method=method,
    )


def _chunk(label: str, *, document_key: str | None = None) -> DocumentChunk:
    document_name = document_key or label
    text = f"{label} chunk text"
    document = SourceDocument.from_text(
        source=f"memory://{document_name}.md",
        text=text,
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title=document_name,
    )
    return DocumentChunk.from_document(
        document=document,
        text=text,
        contextual_text=text,
        chunk_index=0,
    )
