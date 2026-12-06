import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, RetrievalCandidate, SourceDocument
from retrieval.reranker import CandidateReranker


class FakeRerankerClient:
    model_name = "fake-reranker"

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[dict[str, object]] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append({"query": query, "texts": texts})
        return self.scores


def test_reranker_scores_original_text_not_contextual_text() -> None:
    candidate = _candidate(
        "refund",
        text="Refunds usually take five days.",
        contextual_text="Payments > Refunds: misleading prefix",
        rank=1,
    )
    client = FakeRerankerClient([2.0])
    reranker = CandidateReranker(client=client)

    reranked = reranker.rerank("How long do refunds take?", [candidate])

    assert client.calls == [
        {
            "query": "How long do refunds take?",
            "texts": ["Refunds usually take five days."],
        }
    ]
    assert reranked[0].chunk == candidate.chunk


def test_reranker_sorts_by_sigmoid_normalized_score() -> None:
    candidates = [
        _candidate("low", rank=1),
        _candidate("middle", rank=2),
        _candidate("high", rank=3),
    ]
    reranker = CandidateReranker(client=FakeRerankerClient([-5.0, 0.0, 5.0]))

    reranked = reranker.rerank("query", candidates)

    assert [candidate.chunk.chunk_id for candidate in reranked] == [
        "high",
        "middle",
        "low",
    ]
    assert [candidate.rank for candidate in reranked] == [1, 2, 3]
    assert all(
        candidate.retrieval_method == RetrievalMethod.RERANKER
        for candidate in reranked
    )
    assert reranked[0].score == pytest.approx(0.993307, rel=1e-5)
    assert reranked[1].score == pytest.approx(0.5)
    assert reranked[2].score == pytest.approx(0.00669285, rel=1e-5)


def test_reranker_respects_top_k() -> None:
    candidates = [
        _candidate("one", rank=1),
        _candidate("two", rank=2),
        _candidate("three", rank=3),
    ]
    reranker = CandidateReranker(client=FakeRerankerClient([0.1, 0.2, 0.3]))

    reranked = reranker.rerank("query", candidates, top_k=2)

    assert [candidate.chunk.chunk_id for candidate in reranked] == ["three", "two"]
    assert len(reranked) == 2


def test_reranker_uses_original_rank_as_tie_breaker() -> None:
    candidates = [
        _candidate("rank-two", rank=2),
        _candidate("rank-one", rank=1),
    ]
    reranker = CandidateReranker(client=FakeRerankerClient([1.0, 1.0]))

    reranked = reranker.rerank("query", candidates)

    assert [candidate.chunk.chunk_id for candidate in reranked] == [
        "rank-one",
        "rank-two",
    ]


def test_reranker_handles_empty_candidates() -> None:
    reranker = CandidateReranker(client=FakeRerankerClient([]))

    assert reranker.rerank("query", []) == []


def test_reranker_rejects_invalid_results() -> None:
    with pytest.raises(ValueError, match="top_k"):
        CandidateReranker(client=FakeRerankerClient([])).rerank("query", [], top_k=0)

    with pytest.raises(ValueError, match="different number of scores"):
        CandidateReranker(client=FakeRerankerClient([1.0])).rerank(
            "query",
            [_candidate("one", rank=1), _candidate("two", rank=2)],
        )


def _candidate(
    label: str,
    *,
    rank: int,
    text: str | None = None,
    contextual_text: str | None = None,
) -> RetrievalCandidate:
    chunk_text = text or f"{label} chunk text"
    document = SourceDocument.from_text(
        source=f"memory://{label}.md",
        text=chunk_text,
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title=label,
    )
    chunk = DocumentChunk.from_document(
        document=document,
        text=chunk_text,
        contextual_text=contextual_text or chunk_text,
        chunk_index=0,
    ).model_copy(update={"chunk_id": label})
    return RetrievalCandidate(
        chunk=chunk,
        score=1 / rank,
        rank=rank,
        retrieval_method=RetrievalMethod.HYBRID,
    )
