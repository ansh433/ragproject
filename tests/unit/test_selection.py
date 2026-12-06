import pytest

from experiments.selection import edge_warnings, select_winner
from experiments.sweep import ExperimentSpec

SPEC = ExperimentSpec(step="S", base=None, primary_metric="evidence_recall@5", sweep={"retrieve.candidates_k": [10, 20, 50]})


def row(hash_, value, ci_low, p95, chunks=100, **extra):
    return {
        "config_hash": hash_, "label": hash_, "evidence_recall@5": str(value), "primary_ci_low": str(ci_low),
        "latency_p95_ms": str(p95), "chunks": str(chunks), **{k: str(v) for k, v in extra.items()},
    }


def test_clear_leader_wins() -> None:
    rows = [row("a", 0.50, 0.40, 100), row("b", 0.80, 0.75, 900)]
    selection = select_winner(SPEC, rows)
    assert selection.winner["config_hash"] == "b"
    assert selection.runner_up["config_hash"] == "a"


def test_tie_within_ci_goes_to_lower_p95_then_fewer_chunks() -> None:
    rows = [row("lead", 0.80, 0.70, 900), row("fast", 0.75, 0.6, 100, chunks=500), row("fast_small", 0.72, 0.6, 100, chunks=50), row("slow", 0.65, 0.5, 10)]
    selection = select_winner(SPEC, rows)
    assert selection.leader["config_hash"] == "lead"
    assert {r["config_hash"] for r in selection.tied} == {"lead", "fast", "fast_small"}
    assert selection.winner["config_hash"] == "fast_small"


def test_guard_rejects_configs_losing_too_much_of_guard_metric() -> None:
    spec = ExperimentSpec(step="R", base=None, primary_metric="context_precision@final", guard={"metric": "evidence_recall@final", "max_drop": 0.03})
    reference = {"evidence_recall@final": "0.60"}
    rows = [
        {"config_hash": "precise", "context_precision@final": "0.9", "evidence_recall@final": "0.50", "primary_ci_low": "0.85", "latency_p95_ms": "1", "chunks": "1"},
        {"config_hash": "ok", "context_precision@final": "0.7", "evidence_recall@final": "0.58", "primary_ci_low": "0.65", "latency_p95_ms": "1", "chunks": "1"},
    ]
    selection = select_winner(spec, rows, reference=reference)
    assert selection.winner["config_hash"] == "ok"
    assert [r["config_hash"] for r in selection.rejected_by_guard] == ["precise"]


def test_all_rejected_by_guard_raises() -> None:
    spec = ExperimentSpec(step="R", base=None, primary_metric="m", guard={"metric": "g", "max_drop": 0.0})
    with pytest.raises(ValueError):
        select_winner(spec, [{"config_hash": "x", "m": "1", "g": "0"}], reference={"g": "1"})


def test_edge_warnings() -> None:
    assert edge_warnings(SPEC, {"retrieve.candidates_k": 50})
    assert edge_warnings(SPEC, {"retrieve.candidates_k": 10})
    assert not edge_warnings(SPEC, {"retrieve.candidates_k": 20})
    assert not edge_warnings(SPEC, {})


def test_no_rows_raises() -> None:
    with pytest.raises(ValueError):
        select_winner(SPEC, [])
