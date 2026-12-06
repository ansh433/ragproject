"""Run logging behind a small protocol so MLflow (or similar) can slot in later.

RunLogger writes plain files:
  runs/leaderboard.csv                    one row per (step, config_hash, split) - committed
  runs/<step>/<run_id>/config.json        full RAGConfig
  runs/<step>/<run_id>/env.json           git sha/dirty, package versions, dataset commit, split, seed
  runs/<step>/<run_id>/per_example.jsonl  one record per question
  runs/<step>/<run_id>/metrics.json       aggregates, per question_type, CI on the primary metric
  runs/<step>/<run_id>/log.txt
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from config.settings import BASE_DIR

RUNS_DIR = BASE_DIR / "runs"
LEADERBOARD = "leaderboard.csv"
LEADERBOARD_KEY = ("step", "config_hash", "split")
LEADERBOARD_FIXED = [
    "step", "split", "config_hash", "index_key", "run_id", "finished_at", "label",
    "n", "primary_metric", "primary_value", "primary_ci_low", "primary_ci_high",
]
TRACKED_PACKAGES = (
    "chromadb", "sentence-transformers", "torch", "transformers", "pypdf",
    "pdfplumber", "pydantic", "google-genai", "numpy",
)


class ExperimentLogger(Protocol):
    def is_done(self, step: str, config_hash: str, split: str) -> bool: ...

    def start_run(self, *, step: str, config: dict[str, Any], env: dict[str, Any], config_hash: str) -> str: ...

    def log_example(self, run_id: str, record: dict[str, Any]) -> None: ...

    def log_text(self, run_id: str, line: str) -> None: ...

    def end_run(self, run_id: str, *, metrics: dict[str, Any], leaderboard_row: dict[str, Any]) -> None: ...


class RunLogger:
    def __init__(self, root: Path = RUNS_DIR) -> None:
        self.root = Path(root)
        self._dirs: dict[str, Path] = {}

    # ------------------------------------------------------------ leaderboard

    @property
    def leaderboard_path(self) -> Path:
        return self.root / LEADERBOARD

    def read_leaderboard(self) -> list[dict[str, str]]:
        if not self.leaderboard_path.exists():
            return []
        with self.leaderboard_path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def is_done(self, step: str, config_hash: str, split: str) -> bool:
        return any(
            (row["step"], row["config_hash"], row["split"]) == (step, config_hash, split)
            for row in self.read_leaderboard()
        )

    def _upsert_leaderboard(self, row: dict[str, Any]) -> None:
        rows = [
            existing for existing in self.read_leaderboard()
            if tuple(existing.get(key) for key in LEADERBOARD_KEY) != tuple(str(row[key]) for key in LEADERBOARD_KEY)
        ]
        rows.append({key: _cell(value) for key, value in row.items()})
        extra = sorted({key for item in rows for key in item} - set(LEADERBOARD_FIXED))
        columns = LEADERBOARD_FIXED + extra
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.leaderboard_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for item in rows:
                writer.writerow({key: item.get(key, "") for key in columns})
        tmp.replace(self.leaderboard_path)

    # ------------------------------------------------------------ runs

    def start_run(self, *, step: str, config: dict[str, Any], env: dict[str, Any], config_hash: str) -> str:
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{config_hash[:8]}"
        directory = self.root / step / run_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(config, indent=2))
        (directory / "env.json").write_text(json.dumps(env, indent=2))
        (directory / "per_example.jsonl").write_text("")
        self._dirs[run_id] = directory
        return run_id

    def run_dir(self, run_id: str) -> Path:
        return self._dirs[run_id]

    def log_example(self, run_id: str, record: dict[str, Any]) -> None:
        with (self._dirs[run_id] / "per_example.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_text(self, run_id: str, line: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with (self._dirs[run_id] / "log.txt").open("a", encoding="utf-8") as file:
            file.write(f"[{stamp}] {line}\n")

    def end_run(self, run_id: str, *, metrics: dict[str, Any], leaderboard_row: dict[str, Any]) -> None:
        (self._dirs[run_id] / "metrics.json").write_text(json.dumps(metrics, indent=2))
        self._upsert_leaderboard({**leaderboard_row, "run_id": run_id})


def _cell(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


# ------------------------------------------------------------ environment


def _git(*args: str, cwd: Path = BASE_DIR) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect_env(*, split: str, seed: int, dataset_commit: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    from experiments.factory import runtime_info

    git_sha = _git("rev-parse", "HEAD")
    git_dirty: bool | str = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if git_sha == "unknown" and (BASE_DIR / "GIT_SHA").exists():
        # code shipped without .git (e.g. to Kaggle): sha written by git archive packaging
        git_sha = (BASE_DIR / "GIT_SHA").read_text().strip()
        git_dirty = False
    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "runtime": runtime_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "financebench_commit": dataset_commit,
        "split": split,
        "seed": seed,
        "started_at": datetime.now(timezone.utc).isoformat(),
        **(extra or {}),
    }
