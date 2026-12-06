"""Pick a step's winner from leaderboard rows.

Rule: best primary metric; any config whose value lies inside the leader's 95%
CI counts as tied, and ties go to lower p95 latency, then fewer chunks. An
optional guard rejects configs that lose more than ``max_drop`` of a second
metric relative to the reference (the previous step's winner).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from experiments.sweep import ExperimentSpec


@dataclass
class Selection:
    winner: dict[str, Any]
    leader: dict[str, Any]
    runner_up: dict[str, Any] | None
    tied: list[dict[str, Any]]
    rejected_by_guard: list[dict[str, Any]] = field(default_factory=list)
    edge_warnings: list[str] = field(default_factory=list)


def _f(row: dict[str, Any], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def select_winner(
    spec: ExperimentSpec,
    rows: list[dict[str, Any]],
    *,
    reference: dict[str, Any] | None = None,
    overrides_by_hash: dict[str, dict[str, Any]] | None = None,
) -> Selection:
    if not rows:
        raise ValueError(f"No leaderboard rows for step {spec.step}")

    metric = spec.primary_metric
    eligible = list(rows)
    rejected: list[dict[str, Any]] = []
    if spec.guard and reference is not None:
        guard_metric = spec.guard["metric"]
        floor = _f(reference, guard_metric) - float(spec.guard["max_drop"])
        eligible = [row for row in rows if _f(row, guard_metric) >= floor - 1e-9]
        rejected = [row for row in rows if row not in eligible]
        if not eligible:
            raise ValueError("Every config failed the guard; keep the previous winner.")

    ranked = sorted(eligible, key=lambda row: -_f(row, metric))
    leader = ranked[0]
    ci_low = _f(leader, "primary_ci_low")
    if ci_low != ci_low:  # NaN -> no CI recorded, no ties
        ci_low = _f(leader, metric)
    tied = [row for row in ranked if _f(row, metric) >= ci_low - 1e-12]
    winner = sorted(tied, key=lambda row: (_f(row, "latency_p95_ms"), _f(row, "chunks"), -_f(row, metric)))[0]
    runner_up = next((row for row in ranked if row is not winner), None)

    return Selection(
        winner=winner,
        leader=leader,
        runner_up=runner_up,
        tied=tied,
        rejected_by_guard=rejected,
        edge_warnings=edge_warnings(spec, (overrides_by_hash or {}).get(winner["config_hash"], {})),
    )


def edge_warnings(spec: ExperimentSpec, winner_overrides: dict[str, Any]) -> list[str]:
    """Numeric sweep values where the winner sits at the min or max of the range."""
    warnings = []
    for key, values in spec.sweep.items():
        numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if len(numeric) < 2 or key not in winner_overrides:
            continue
        value = winner_overrides[key]
        if value in (min(numeric), max(numeric)):
            side = "max" if value == max(numeric) else "min"
            warnings.append(f"{key}={value} is the {side} of {sorted(numeric)}: add one value beyond it and rerun once")
    return warnings
