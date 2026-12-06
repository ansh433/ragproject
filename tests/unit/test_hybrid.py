import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, RetrievalCandidate, SourceDocument
from retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


class FakeVectorRetriever:
    def __init__(self, candidates: list[RetrievalCandidate]) -> None:
        self.candidates = candidates
        self.calls: list[dict[str, object]] = []

    def query(
        self,
        query: str,
        *,
        collection_name: str,
        top_k: int,
        where: dict[str, object] | None = None,
    ) -> list[RetrievalCandidate]:
        self.calls.append(
            {
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "where": where,
            }
        )
        return self.candidates[:top_k]


class FakeKeywordRetriever:
    def __init__(self, candidates: list[RetrievalCandidate]) -> None:
        self.candidates = candidates
        self.calls: list[dict[str, object]] = []

    def query(
        self,
        query: str,
        *,
        top_k: int,
        collection_name: str | None = None,
        where: dict[str, object] | None = None,
    ) -> list[RetrievalCandidate]:
        self.calls.append(
            {
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "where": where,
            }
        )
        return self.candidates[:top_k]


def test_hybrid_retriever_queries_both_retrievers_and_fuses_results() -> None:
    shared_vector = _candidate("shared", rank=2, method=RetrievalMethod.VECTOR)
    vector_only = _candidate("vector-only", rank=1, method=RetrievalMethod.VECTOR)
    shared_bm25 = _candidate("shared", rank=1, method=RetrievalMethod.BM25)
    bm25_only = _candidate("bm25-only", rank=2, method=RetrievalMethod.BM25)
    vector_retriever = FakeVectorRetriever([vector_only, shared_vector])
    keyword_retriever = FakeKeywordRetriever([shared_bm25, bm25_only])
    hybrid = HybridRetriever(
        vector_retriever=vector_retriever,
        keyword_retriever=keyword_retriever,
        rrf_k=60,
    )

    candidates = hybrid.query(
        "refund card_declined",
        collection_name="demo",
        vector_top_k=2,
        bm25_top_k=2,
        hybrid_top_k=2,
        where={"category": "errors"},
    )

    assert [candidate.chunk.chunk_id for candidate in candidates] == [
        "shared",
        "vector-only",
    ]
    assert all(
        candidate.retrieval_method == RetrievalMethod.HYBRID
        for candidate in candidates
    )
    assert vector_retriever.calls == [
        {
            "query": "refund card_declined",
            "collection_name": "demo",
            "top_k": 2,
            "where": {"category": "errors"},
        }
    ]
    assert keyword_retriever.calls == [
        {
            "query": "refund card_declined",
            "collection_name": "demo",
            "top_k": 2,
            "where": {"category": "errors"},
        }
    ]


def test_rrf_boosts_candidate_present_in_both_lists() -> None:
    shared = _candidate("shared", rank=3, method=RetrievalMethod.VECTOR)
    vector_only = _candidate("vector-only", rank=1, method=RetrievalMethod.VECTOR)
    bm25_shared = _candidate("shared", rank=1, method=RetrievalMethod.BM25)
    bm25_only = _candidate("bm25-only", rank=2, method=RetrievalMethod.BM25)

    candidates = reciprocal_rank_fusion(
        [
            [vector_only, shared],
            [bm25_shared, bm25_only],
        ],
        rrf_k=60,
    )

    assert candidates[0].chunk.chunk_id == shared.chunk.chunk_id
    assert candidates[0].retrieval_method == RetrievalMethod.HYBRID
    assert candidates[0].rank == 1


def test_rrf_keeps_candidates_that_appear_in_only_one_list() -> None:
    vector_only = _candidate("vector-only", rank=1, method=RetrievalMethod.VECTOR)
    bm25_only = _candidate("bm25-only", rank=1, method=RetrievalMethod.BM25)

    candidates = reciprocal_rank_fusion([[vector_only], [bm25_only]], rrf_k=60)

    assert {candidate.chunk.chunk_id for candidate in candidates} == {
        vector_only.chunk.chunk_id,
        bm25_only.chunk.chunk_id,
    }


def test_rrf_deduplicates_within_the_same_ranked_list() -> None:
    duplicate_rank_1 = _candidate("duplicate", rank=1, method=RetrievalMethod.VECTOR)
    duplicate_rank_2 = _candidate("duplicate", rank=2, method=RetrievalMethod.VECTOR)

    candidates = reciprocal_rank_fusion(
        [[duplicate_rank_1, duplicate_rank_2]],
        rrf_k=60,
    )

    assert len(candidates) == 1
    assert candidates[0].score == pytest.approx(1 / 61)


def test_rrf_respects_top_k() -> None:
    candidates = reciprocal_rank_fusion(
        [
            [
                _candidate("one", rank=1),
                _candidate("two", rank=2),
                _candidate("three", rank=3),
            ]
        ],
        top_k=2,
    )

    assert [candidate.rank for candidate in candidates] == [1, 2]
    assert len(candidates) == 2


def test_rrf_uses_deterministic_tie_breaking() -> None:
    first = _candidate("first", rank=1)
    second = _candidate("second", rank=1)

    candidates = reciprocal_rank_fusion([[first, second]], rrf_k=60)

    assert [candidate.chunk.chunk_id for candidate in candidates] == [
        first.chunk.chunk_id,
        second.chunk.chunk_id,
    ]


def test_rrf_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=0)

    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], rrf_k=0)


def _candidate(
    label: str,
    *,
    rank: int,
    method: RetrievalMethod = RetrievalMethod.VECTOR,
) -> RetrievalCandidate:
    chunk = _chunk(label)
    return RetrievalCandidate(
        chunk=chunk,
        score=1 / rank,
        rank=rank,
        retrieval_method=method,
    )


def _chunk(label: str) -> DocumentChunk:
    text = f"{label} chunk text"
    document = SourceDocument.from_text(
        source=f"memory://{label}.md",
        text=text,
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title=label,
    )
    chunk = DocumentChunk.from_document(
        document=document,
        text=text,
        contextual_text=text,
        chunk_index=0,
    )
    return chunk.model_copy(update={"chunk_id": label})
