import math

import pytest

from eval.metrics.retrieval_metrics import (
    RankedHit,
    aggregate,
    bootstrap_ci,
    context_precision,
    evidence_recall_at_k,
    ndcg_at_k,
    page_hit_at_k,
    percentile,
    question_metrics,
    reciprocal_rank,
)

MISS = RankedHit(relevant_to=(False, False))
E0 = RankedHit(relevant_to=(True, False), page_hit=True)
E1 = RankedHit(relevant_to=(False, True))  # relevant by text only, not a page hit
BOTH = RankedHit(relevant_to=(True, True), page_hit=True)


def test_evidence_recall_counts_covered_evidence_items() -> None:
    hits = [MISS, E0, MISS, E1]
    assert evidence_recall_at_k(hits, 2, 1) == 0.0
    assert evidence_recall_at_k(hits, 2, 2) == 0.5
    assert evidence_recall_at_k(hits, 2, 4) == 1.0
    assert evidence_recall_at_k(hits, 2, 20) == 1.0  # k beyond list length


def test_evidence_recall_duplicates_do_not_double_count() -> None:
    assert evidence_recall_at_k([E0, E0, E0], 2, 3) == 0.5


def test_evidence_recall_rejects_zero_evidence() -> None:
    with pytest.raises(ValueError):
        evidence_recall_at_k([E0], 0, 1)


def test_page_hit_uses_page_flag_only() -> None:
    assert page_hit_at_k([MISS, E1], 2) == 0.0
    assert page_hit_at_k([MISS, E0], 1) == 0.0
    assert page_hit_at_k([MISS, E0], 2) == 1.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank([MISS, MISS, E1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([E0]) == 1.0
    assert reciprocal_rank([MISS]) == 0.0
    assert reciprocal_rank([]) == 0.0


def test_ndcg_perfect_and_novelty() -> None:
    assert ndcg_at_k([E0, E1], 2) == pytest.approx(1.0)
    assert ndcg_at_k([BOTH], 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    # a second chunk covering the same evidence earns nothing
    assert ndcg_at_k([E0, E0, E1], 2) == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k([MISS, MISS], 2) == 0.0


def test_ndcg_cuts_at_k() -> None:
    hits = [MISS] * 10 + [E0]
    assert ndcg_at_k(hits, 1, 10) == 0.0


def test_context_precision() -> None:
    assert context_precision([E0, MISS, E1, MISS, MISS, BOTH], 5) == pytest.approx(2 / 5)
    assert context_precision([E0, MISS], 5) == pytest.approx(1 / 2)
    assert context_precision([], 5) == 0.0


def test_question_metrics_keys_and_final() -> None:
    metrics = question_metrics([MISS, E0, E1], n_evidence=2, final_k=2)
    assert metrics["evidence_recall@1"] == 0.0
    assert metrics["evidence_recall@3"] == 1.0
    assert metrics["evidence_recall@final"] == 0.5
    assert metrics["context_precision@final"] == 0.5
    assert metrics["page_hit@20"] == 1.0
    assert metrics["mrr"] == 0.5
    assert set(metrics) >= {"evidence_recall@5", "evidence_recall@10", "evidence_recall@20", "ndcg@10"}


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == pytest.approx(9.5)
    assert percentile([], 50) == 0.0


def test_bootstrap_ci_brackets_mean_and_is_deterministic() -> None:
    values = [0.0] * 30 + [1.0] * 45
    low, high = bootstrap_ci(values)
    assert low < 0.6 < high
    assert (low, high) == bootstrap_ci(values)
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_aggregate_breaks_down_by_question_type() -> None:
    rows = [
        {"question_type": "a", "metrics": {"m": 1.0}},
        {"question_type": "a", "metrics": {"m": 0.0}},
        {"question_type": "b", "metrics": {"m": 1.0}},
    ]
    result = aggregate(rows, metric_keys=["m"])
    assert result["overall"]["m"] == pytest.approx(2 / 3)
    assert result["by_question_type"]["a"] == {"n": 2, "m": 0.5}
    assert result["by_question_type"]["b"] == {"n": 1, "m": 1.0}
