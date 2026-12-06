"""Experiment spec (YAML) -> list of RAGConfigs.

Spec format::

    step: P1-CHUNK
    base: P1-PARSE            # baseline | <step whose winner is inherited>
    stage: retrieval          # retrieval | generation
    primary_metric: evidence_recall@5
    guard: {metric: evidence_recall@final, max_drop: 0.03}   # optional
    set: {rerank.top_n: 5}    # optional fixed overrides on the base
    sweep:
      chunk.strategy: [recursive, page, section]
      chunk.size: [1600, 500, 800]
    applies_when:             # sweep key -> condition on other fields
      chunk.size: {chunk.strategy: [recursive]}           # value in list
      rerank.top_n: {rerank.model: {not_in: [null]}}      # value not in list

A swept key whose condition is false keeps the base value; duplicate configs
are dropped (first one wins), so e.g. reranker None x top_n [5, 8] -> 1 config.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from config.experiment import RAGConfig

SPECS_DIR = Path(__file__).resolve().parent.parent / "config" / "experiments"
WINNERS_DIR = SPECS_DIR / "winners"


@dataclass(frozen=True)
class SweepPoint:
    config: RAGConfig
    overrides: dict[str, Any]  # only the swept keys that applied

    @property
    def label(self) -> str:
        if not self.overrides:
            return "base"
        return ", ".join(f"{key}={_fmt(value)}" for key, value in self.overrides.items())


@dataclass
class ExperimentSpec:
    step: str
    base: str | None
    primary_metric: str
    stage: str = "retrieval"
    description: str = ""
    set: dict[str, Any] = field(default_factory=dict)
    sweep: dict[str, list[Any]] = field(default_factory=dict)
    applies_when: dict[str, dict[str, Any]] = field(default_factory=dict)
    guard: dict[str, Any] | None = None
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentSpec":
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            step=data["step"],
            base=data.get("base"),
            primary_metric=data["primary_metric"],
            stage=data.get("stage", "retrieval"),
            description=data.get("description", ""),
            set=data.get("set") or {},
            sweep=data.get("sweep") or {},
            applies_when=data.get("applies_when") or {},
            guard=data.get("guard"),
            path=path,
        )


def condition_holds(config: RAGConfig, condition: dict[str, Any]) -> bool:
    for dotted, rule in condition.items():
        value = config.get(dotted)
        if isinstance(rule, dict):
            if "in" in rule and value not in rule["in"]:
                return False
            if "not_in" in rule and value in rule["not_in"]:
                return False
        elif isinstance(rule, list):
            if value not in rule:
                return False
        elif value != rule:
            return False
    return True


def expand(spec: ExperimentSpec, base: RAGConfig) -> list[SweepPoint]:
    base = base.with_overrides(spec.set) if spec.set else base
    keys = list(spec.sweep)
    points: list[SweepPoint] = []
    seen: set[str] = set()

    for values in itertools.product(*(spec.sweep[key] for key in keys)) if keys else [()]:
        combo = dict(zip(keys, values, strict=True))
        candidate = base.with_overrides(combo)
        applied = {
            key: value
            for key, value in combo.items()
            if key not in spec.applies_when or condition_holds(candidate, spec.applies_when[key])
        }
        config = base.with_overrides(applied)
        digest = config.config_hash()
        if digest in seen:
            continue
        seen.add(digest)
        points.append(SweepPoint(config=config, overrides=applied))
    return points


# ------------------------------------------------------------ specs & winners


def load_specs(directory: Path = SPECS_DIR) -> dict[str, ExperimentSpec]:
    specs = {}
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "step" in data:
            spec = ExperimentSpec.load(path)
            specs[spec.step] = spec
    return specs


def winner_path(step: str, directory: Path = WINNERS_DIR) -> Path:
    return directory / f"{step}.json"


def save_winner(step: str, config: RAGConfig, info: dict[str, Any], directory: Path = WINNERS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = winner_path(step, directory)
    path.write_text(json.dumps({"step": step, "config_hash": config.config_hash(), **info, "config": config.model_dump(mode="json")}, indent=2))
    return path


def resolve_base(
    spec: ExperimentSpec,
    *,
    specs: dict[str, ExperimentSpec] | None = None,
    winners_dir: Path = WINNERS_DIR,
) -> tuple[RAGConfig, bool]:
    """Config this step starts from, and whether it is final (False = provisional:
    an earlier step has no recorded winner yet, so its own base is used)."""
    if spec.base in (None, "baseline"):
        return RAGConfig(), True

    path = winner_path(spec.base, winners_dir)
    if path.exists():
        return RAGConfig.model_validate(json.loads(path.read_text())["config"]), True

    specs = specs if specs is not None else load_specs()
    if spec.base not in specs:
        raise KeyError(f"Unknown base step '{spec.base}' for {spec.step}")
    parent = specs[spec.base]
    parent_base, _ = resolve_base(parent, specs=specs, winners_dir=winners_dir)
    if parent.set:
        parent_base = parent_base.with_overrides(parent.set)
    return parent_base, False


def _fmt(value: Any) -> str:
    return "None" if value is None else str(value)
