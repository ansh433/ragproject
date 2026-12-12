import json
from pathlib import Path

import pytest

from config.experiment import RAGConfig
from experiments.sweep import (
    SPECS_DIR,
    ExperimentSpec,
    condition_holds,
    expand,
    load_specs,
    resolve_base,
    save_winner,
)


def _spec(**kwargs) -> ExperimentSpec:
    return ExperimentSpec(step=kwargs.pop("step", "S"), base=None, primary_metric="m", **kwargs)


def test_plain_product() -> None:
    spec = _spec(sweep={"retrieve.mode": ["vector", "bm25", "hybrid"], "retrieve.candidates_k": [20, 50, 10], "query.scope": ["all", "company_year"]})
    assert len(expand(spec, RAGConfig())) == 18


def test_applies_when_drops_inapplicable_values_and_dedupes() -> None:
    spec = _spec(
        sweep={"rerank.model": [None, "BAAI/bge-reranker-base"], "rerank.top_n": [5, 8]},
        applies_when={"rerank.top_n": {"rerank.model": {"not_in": [None]}}},
    )
    points = expand(spec, RAGConfig())
    assert len(points) == 3
    assert points[0].overrides == {"rerank.model": None}
    assert {p.config.rerank.top_n for p in points if p.config.rerank.model} == {5, 8}


def test_chunk_sweep_has_ten_configs_and_size_only_for_recursive() -> None:
    spec = ExperimentSpec.load(SPECS_DIR / "p1_chunk.yaml")
    points = expand(spec, RAGConfig())
    assert len(points) == 10
    for point in points:
        if point.config.chunk.strategy != "recursive":
            assert "chunk.size" not in point.overrides
            assert point.config.chunk.size == RAGConfig().chunk.size


def test_condition_forms() -> None:
    config = RAGConfig()
    assert condition_holds(config, {"chunk.strategy": ["recursive"]})
    assert not condition_holds(config, {"chunk.strategy": ["page"]})
    assert condition_holds(config, {"rerank.model": {"not_in": [None]}})
    assert condition_holds(config, {"retrieve.mode": "hybrid"})


def test_set_overrides_apply_before_sweep() -> None:
    spec = _spec(set={"rerank.top_n": 8}, sweep={"retrieve.candidates_k": [20]})
    point = expand(spec, RAGConfig())[0]
    assert point.config.rerank.top_n == 8 and point.config.retrieve.candidates_k == 20


def test_empty_sweep_gives_base() -> None:
    points = expand(_spec(), RAGConfig())
    assert len(points) == 1 and points[0].label == "base"


def test_unknown_field_is_an_error() -> None:
    with pytest.raises(KeyError):
        expand(_spec(sweep={"retrieve.nope": [1]}), RAGConfig())


def test_repo_plan_sizes_match_the_plan() -> None:
    specs = load_specs()
    sizes = {step: len(expand(spec, resolve_base(spec, specs=specs)[0])) for step, spec in specs.items()}
    assert sizes == {
        "BASELINE": 1, "P1-PARSE": 2, "P1-CHUNK": 10, "P1-EMBED": 1,
        "P1-RETR": 18, "P1-RERANK": 12, "P2-GEN": 1, "FINAL": 2,
    }
    assert sum(sizes.values()) == 47


def test_resolve_base_is_provisional_until_winner_saved(tmp_path: Path) -> None:
    specs = {
        "A": ExperimentSpec(step="A", base="baseline", primary_metric="m", set={"rerank.top_n": 8}),
        "B": ExperimentSpec(step="B", base="A", primary_metric="m"),
    }
    base, final = resolve_base(specs["B"], specs=specs, winners_dir=tmp_path)
    assert not final and base.rerank.top_n == 8

    winner = RAGConfig().with_overrides({"retrieve.candidates_k": 50})
    save_winner("A", winner, {"note": "x"}, directory=tmp_path)
    base, final = resolve_base(specs["B"], specs=specs, winners_dir=tmp_path)
    assert final and base == winner
    assert json.loads((tmp_path / "A.json").read_text())["config_hash"] == winner.config_hash()
