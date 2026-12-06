from config.settings import (
    CONFIDENCE_CANDIDATE_COVERAGE_WEIGHT,
    CONFIDENCE_DOCUMENT_COVERAGE_WEIGHT,
    CONFIDENCE_MIN_CANDIDATES,
    CONFIDENCE_MIN_DOCUMENTS,
    CONFIDENCE_RRF_SIGNALS,
    CONFIDENCE_THRESHOLD,
    CONFIDENCE_TOP_SCORE_WEIGHT,
    RRF_K,
)
from core.enums import RetrievalMethod
from core.models import RetrievalCandidate


def score_retrieval_confidence(
    candidates: list[RetrievalCandidate],
    *,
    minimum_candidates: int = CONFIDENCE_MIN_CANDIDATES,
    minimum_documents: int = CONFIDENCE_MIN_DOCUMENTS,
) -> float:
    if minimum_candidates <= 0:
        raise ValueError("minimum_candidates must be greater than 0")
    if minimum_documents <= 0:
        raise ValueError("minimum_documents must be greater than 0")
    if not candidates:
        return 0.0

    top_score_component = _top_score_component(candidates)
    candidate_coverage = min(len(candidates) / minimum_candidates, 1.0)
    document_coverage = min(
        _unique_document_count(candidates) / minimum_documents,
        1.0,
    )

    confidence = (
        CONFIDENCE_TOP_SCORE_WEIGHT * top_score_component
        + CONFIDENCE_CANDIDATE_COVERAGE_WEIGHT * candidate_coverage
        + CONFIDENCE_DOCUMENT_COVERAGE_WEIGHT * document_coverage
    )
    return _clamp(confidence)


def should_answer(
    confidence: float,
    *,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> bool:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    return confidence >= threshold


def _top_score_component(candidates: list[RetrievalCandidate]) -> float:
    top_candidate = min(candidates, key=lambda candidate: candidate.rank)

    if top_candidate.retrieval_method == RetrievalMethod.VECTOR:
        return _clamp(top_candidate.score)
    if top_candidate.retrieval_method == RetrievalMethod.HYBRID:
        return _normalize_hybrid_score(top_candidate.score)
    if top_candidate.retrieval_method == RetrievalMethod.BM25:
        return _normalize_against_candidate_max(top_candidate.score, candidates)
    if top_candidate.retrieval_method == RetrievalMethod.RERANKER:
        return _clamp(top_candidate.score)

    return 0.0


def _normalize_hybrid_score(score: float) -> float:
    ideal_rrf_score = CONFIDENCE_RRF_SIGNALS / (RRF_K + 1)
    if ideal_rrf_score <= 0:
        return 0.0

    return _clamp(score / ideal_rrf_score)


def _normalize_against_candidate_max(
    score: float,
    candidates: list[RetrievalCandidate],
) -> float:
    max_score = max(candidate.score for candidate in candidates)
    if max_score <= 0:
        return 0.0

    return _clamp(score / max_score)


def _unique_document_count(candidates: list[RetrievalCandidate]) -> int:
    return len({candidate.chunk.document_id for candidate in candidates})


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
