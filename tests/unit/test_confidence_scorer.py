import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, RetrievalCandidate, SourceDocument
from retrieval.confidence_scorer import score_retrieval_confidence, should_answer


def test_confidence_is_zero_without_candidates() -> None:
    assert score_retrieval_confidence([]) == 0.0


def test_vector_confidence_uses_top_score_and_coverage() -> None:
    candidates = [
        _candidate("a", score=0.9, rank=1, method=RetrievalMethod.VECTOR),
        _candidate("b", score=0.7, rank=2, method=RetrievalMethod.VECTOR),
    ]

    confidence = score_retrieval_confidence(candidates)

    assert confidence == pytest.approx(0.94)
    assert should_answer(confidence)


def test_single_low_vector_candidate_does_not_pass_threshold() -> None:
    candidates = [
        _candidate("a", score=0.2, rank=1, method=RetrievalMethod.VECTOR),
    ]

    confidence = score_retrieval_confidence(candidates)

    assert confidence == pytest.approx(0.395)
    assert not should_answer(confidence)


def test_hybrid_confidence_normalizes_rrf_score() -> None:
    ideal_rank_one_in_two_lists = 2 / 61
    candidates = [
        _candidate(
            "a",
            score=ideal_rank_one_in_two_lists,
            rank=1,
            method=RetrievalMethod.HYBRID,
        ),
        _candidate(
            "b",
            score=1 / 62,
            rank=2,
            method=RetrievalMethod.HYBRID,
        ),
    ]

    confidence = score_retrieval_confidence(candidates)

    assert confidence == pytest.approx(1.0)


def test_bm25_confidence_normalizes_against_current_result_set() -> None:
    candidates = [
        _candidate("a", score=8.0, rank=1, method=RetrievalMethod.BM25),
        _candidate("b", score=4.0, rank=2, method=RetrievalMethod.BM25),
    ]

    confidence = score_retrieval_confidence(candidates)

    assert confidence == pytest.approx(1.0)


def test_confidence_counts_document_coverage() -> None:
    same_doc_candidates = [
        _candidate("a", score=0.9, rank=1, method=RetrievalMethod.VECTOR, document_key="doc"),
        _candidate("b", score=0.8, rank=2, method=RetrievalMethod.VECTOR, document_key="doc"),
    ]

    confidence = score_retrieval_confidence(
        same_doc_candidates,
        minimum_documents=2,
    )

    assert confidence == pytest.approx(0.865)


def test_confidence_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="minimum_candidates"):
        score_retrieval_confidence([], minimum_candidates=0)

    with pytest.raises(ValueError, match="minimum_documents"):
        score_retrieval_confidence([], minimum_documents=0)

    with pytest.raises(ValueError, match="threshold"):
        should_answer(0.5, threshold=1.5)


def _candidate(
    label: str,
    *,
    score: float,
    rank: int,
    method: RetrievalMethod,
    document_key: str | None = None,
) -> RetrievalCandidate:
    chunk = _chunk(label, document_key=document_key)
    return RetrievalCandidate(
        chunk=chunk,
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
