"""Retrieval metrics over a ranked list of judged chunks (no LLM involved).

Each retrieved chunk is reduced to a ``RankedHit``: which evidence items it is
relevant to (full relevance rule) and whether it is a strict page hit.

Definitions (per question; dataset metric = mean over questions):
- evidence_recall@k  share of the question's evidence items covered by at least
                     one relevant chunk in the top k.
- page_hit@k         1 if any top-k chunk is from an evidence doc and its page
                     span contains an evidence page (page rule only), else 0.
- MRR                1 / rank of the first relevant chunk (0 if none).
- nDCG@10            binary gains with novelty: a chunk gains 1 only when it
                     covers an evidence item not covered higher up; the ideal
                     ranking covers all evidence items in the first positions.
- context_precision@final  share of the chunks handed to generation that are
                     relevant to any evidence item.
- evidence_recall@final    evidence_recall over those same chunks.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Any, Iterable

RECALL_KS = (1, 3, 5, 10, 20, 50, 100, 200)


@dataclass(frozen=True)
class RankedHit:
    relevant_to: tuple[bool, ...]
    page_hit: bool = False

    @property
    def relevant(self) -> bool:
        return any(self.relevant_to)


def evidence_recall_at_k(hits: list[RankedHit], n_evidence: int, k: int) -> float:
    if n_evidence <= 0:
        raise ValueError("n_evidence must be positive")
    covered = [False] * n_evidence
    for hit in hits[:k]:
        for index, flag in enumerate(hit.relevant_to):
            covered[index] = covered[index] or flag
    return sum(covered) / n_evidence


def page_hit_at_k(hits: list[RankedHit], k: int) -> float:
    return 1.0 if any(hit.page_hit for hit in hits[:k]) else 0.0


def reciprocal_rank(hits: list[RankedHit]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if hit.relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: list[RankedHit], n_evidence: int, k: int = 10) -> float:
    covered = [False] * n_evidence
    dcg = 0.0
    for position, hit in enumerate(hits[:k], start=1):
        new = [index for index, flag in enumerate(hit.relevant_to) if flag and not covered[index]]
        if new:
            dcg += 1.0 / math.log2(position + 1)
            for index in new:
                covered[index] = True
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(n_evidence, k) + 1))
    return dcg / ideal if ideal else 0.0


def context_precision(hits: list[RankedHit], final_k: int) -> float:
    top = hits[:final_k]
    if not top:
        return 0.0
    return sum(hit.relevant for hit in top) / len(top)


def question_metrics(
    hits: list[RankedHit],
    *,
    n_evidence: int,
    final_k: int,
    ks: Iterable[int] = RECALL_KS,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"evidence_recall@{k}"] = evidence_recall_at_k(hits, n_evidence, k)
        metrics[f"page_hit@{k}"] = page_hit_at_k(hits, k)
    metrics["mrr"] = reciprocal_rank(hits)
    metrics["ndcg@10"] = ndcg_at_k(hits, n_evidence, 10)
    metrics["context_precision@final"] = context_precision(hits, final_k)
    metrics["evidence_recall@final"] = evidence_recall_at_k(hits, n_evidence, final_k)
    metrics["evidence_recall@net"] = evidence_recall_at_k(hits, n_evidence, max(len(hits), 1))
    return metrics


# ------------------------------------------------------------- aggregation


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_ci(
    values: list[float],
    *,
    resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 13,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    )
    return (
        percentile(means, 100 * alpha / 2),
        percentile(means, 100 * (1 - alpha / 2)),
    )


def aggregate(
    rows: list[dict[str, Any]],
    *,
    metric_keys: list[str],
    group_key: str | None = "question_type",
) -> dict[str, Any]:
    """Mean of each metric overall and per group (e.g. question_type)."""
    result: dict[str, Any] = {
        "n": len(rows),
        "overall": {key: _mean(row["metrics"][key] for row in rows) for key in metric_keys},
    }
    if group_key:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row[group_key])].append(row)
        result[f"by_{group_key}"] = {
            name: {
                "n": len(members),
                **{key: _mean(row["metrics"][key] for row in members) for key in metric_keys},
            }
            for name, members in sorted(groups.items())
        }
    return result


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return mean(items) if items else 0.0
