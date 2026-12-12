"""Run one experiment step (or plan all of them).

Examples:
  uv run python scripts/run_experiment.py --spec baseline --split dev --dry-run
  uv run python scripts/run_experiment.py --spec p1_chunk --split dev --resume
  uv run python scripts/run_experiment.py --plan-all --split dev
  uv run python scripts/run_experiment.py --spec p1_chunk --split dev --select
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.experiment import RAGConfig  # noqa: E402
from eval.financebench import (  # noqa: E402
    SPLIT_SEED,
    financebench_commit,
    load_doc_info,
    load_questions,
    questions_for_split,
)
from experiments.estimates import human_seconds  # noqa: E402
from experiments.factory import ComponentFactory  # noqa: E402
from experiments.index_cache import IndexCache  # noqa: E402
from experiments.runner import RunContext, Runner  # noqa: E402
from experiments.selection import select_winner  # noqa: E402
from experiments.sweep import (  # noqa: E402
    SPECS_DIR,
    ExperimentSpec,
    expand,
    load_specs,
    resolve_base,
    save_winner,
    winner_path,
)
from experiments.tracking import RunLogger, collect_env  # noqa: E402

LLM_CALL_LIMIT = 3000
STEP_ORDER = ["BASELINE", "P1-PARSE", "P1-CHUNK", "P1-EMBED", "P1-RETR", "P1-RERANK", "P2-GEN"]


def resolve_spec_path(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    candidate = SPECS_DIR / (value if value.endswith(".yaml") else f"{value}.yaml")
    if candidate.exists():
        return candidate
    specs = load_specs()
    if value in specs and specs[value].path:
        return specs[value].path
    raise FileNotFoundError(f"No spec '{value}' (looked in {SPECS_DIR})")


def format_plan(plan: dict, *, provisional: bool) -> str:
    lines = [
        f"== {plan['step']}  split={plan['split']}  questions={plan['n_questions']}"
        + ("   [PROVISIONAL base: previous step has no winner yet]" if provisional else ""),
        f"configs: {len(plan['configs'])}  (run {sum(r['status'] == 'run' for r in plan['configs'])}, skip {sum(r['status'] != 'run' for r in plan['configs'])})",
    ]
    for row in plan["configs"]:
        lines.append(f"  {row['config_hash']}  idx_{row['index_key']}  {row['status']:<11} {row['label']}")
    lines.append(f"indexes: build {len(plan['indexes_to_build'])}, reuse {len(plan['indexes_to_reuse'])}")
    for status, plans in (("build", plan["indexes_to_build"]), ("reuse", plan["indexes_to_reuse"])):
        for item in plans:
            approx = "" if item.chunks_exact else "~"
            lines.append(
                f"  {status:<5} idx_{item.index_key}  chunks {approx}{item.n_chunks:,}  "
                f"parse={item.parse_status} chunks={item.chunk_status} vectors={item.vector_status}  "
                f"est parse {human_seconds(item.est_parse_s)}, embed {human_seconds(item.est_embed_s)}"
            )
    lines.append(f"LLM calls: {plan['llm_calls']}")
    lines.append(
        f"estimated wall time: {human_seconds(plan['est_seconds'])} "
        f"(parse {human_seconds(plan['est_parse_s'])}, embed {human_seconds(plan['est_embed_s'])}, queries+rerank rest)"
    )
    return "\n".join(lines)


def build_runner() -> tuple[Runner, RunLogger]:
    factory = ComponentFactory()
    logger = RunLogger()
    runner = Runner(
        index_cache=IndexCache(factory=factory),
        factory=factory,
        logger=logger,
        env_builder=collect_env,
    )
    return runner, logger


def build_context(split: str) -> RunContext:
    questions = load_questions()
    return RunContext(
        questions=questions_for_split(split, questions),
        doc_info=load_doc_info(),
        dataset_commit=financebench_commit(),
        split=split,
        seed=SPLIT_SEED,
    )


def plan_all(split: str, *, limit: int | None, resume: bool) -> int:
    runner, _ = build_runner()
    ctx = build_context(split)
    specs = load_specs()
    totals = {"configs": 0, "build": {}, "llm": 0, "seconds": 0.0}
    for step in STEP_ORDER:
        if step not in specs:
            continue
        spec = specs[step]
        base, final = resolve_base(spec, specs=specs)
        points = expand(spec, base)
        plan = runner.plan(spec, points, ctx, limit=limit, resume=resume)
        print(format_plan(plan, provisional=not final))
        print()
        totals["configs"] += len(points)
        for item in plan["indexes_to_build"]:  # an index built in one step is reused by later ones
            totals["build"][item.index_key] = item.est_embed_s
        totals["llm"] += plan["llm_calls"]
        totals["seconds"] += plan["est_seconds"] - plan["est_embed_s"]
    print(
        f"PLAN TOTAL: {totals['configs']} configs, {len(totals['build'])} distinct index builds "
        f"(later steps are provisional until earlier winners exist), {totals['llm']} LLM calls, "
        f"~{human_seconds(totals['seconds'] + sum(totals['build'].values()))} estimated"
    )
    return 0


def select(spec: ExperimentSpec, split: str) -> int:
    logger = RunLogger()
    rows = [row for row in logger.read_leaderboard() if row["step"] == spec.step and row["split"] == split]
    reference = None
    if spec.base and winner_path(spec.base).exists():
        prev = json.loads(winner_path(spec.base).read_text())
        reference = prev.get("leaderboard_row")
    base, _ = resolve_base(spec)
    overrides = {point.config.config_hash(): point.overrides for point in expand(spec, base)}
    try:
        selection = select_winner(spec, rows, reference=reference, overrides_by_hash=overrides)
    except ValueError as error:
        if reference is None or "guard" not in str(error):
            raise
        # every config lost too much against the previous winner: carry it forward
        prev = json.loads(winner_path(spec.base).read_text())
        path = save_winner(
            spec.step,
            RAGConfig.model_validate(prev["config"]),
            {
                "leaderboard_row": reference,
                "kept_previous_winner": spec.base,
                "rejected_by_guard": [row["config_hash"] for row in rows],
                "edge_warnings": [],
            },
        )
        print(f"every config failed the guard; kept the {spec.base} winner -> {path}")
        return 0
    winner_row = selection.winner
    config_path = PROJECT_ROOT / "runs" / spec.step
    run_dir = config_path / winner_row["run_id"]
    config = RAGConfig.model_validate(json.loads((run_dir / "config.json").read_text()))
    path = save_winner(
        spec.step,
        config,
        {
            "leaderboard_row": winner_row,
            "runner_up": selection.runner_up,
            "tied_with_leader": [row["config_hash"] for row in selection.tied],
            "rejected_by_guard": [row["config_hash"] for row in selection.rejected_by_guard],
            "edge_warnings": selection.edge_warnings,
        },
    )
    print(f"winner {winner_row['config_hash']} ({winner_row['label']}): {spec.primary_metric}={winner_row['primary_value']} -> {path}")
    for warning in selection.edge_warnings:
        print(f"EDGE: {warning}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", help="spec file, file stem in config/experiments, or step name")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan-all", action="store_true", help="dry-run every step in order")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--resume", action="store_true", help="skip configs already on the leaderboard for this split")
    parser.add_argument("--select", action="store_true", help="pick the step winner from the leaderboard")
    parser.add_argument("--yes-llm", action="store_true", help=f"allow more than {LLM_CALL_LIMIT} LLM calls")
    args = parser.parse_args(argv)

    if args.plan_all:
        return plan_all(args.split, limit=args.limit, resume=args.resume)
    if not args.spec:
        parser.error("--spec is required unless --plan-all")

    spec = ExperimentSpec.load(resolve_spec_path(args.spec))
    if args.select:
        return select(spec, args.split)

    base, final = resolve_base(spec)
    points = expand(spec, base)
    runner, _ = build_runner()
    ctx = build_context(args.split)
    plan = runner.plan(spec, points, ctx, limit=args.limit, resume=args.resume)
    print(format_plan(plan, provisional=not final))
    if args.dry_run:
        return 0
    if not final:
        print("refusing to run: the previous step has no recorded winner (run it and --select first)")
        return 2
    if args.split == "test":
        print("NOTE: test split. Run it exactly once, on the baseline and the final config.")
    if plan["llm_calls"] > LLM_CALL_LIMIT and not args.yes_llm:
        print(f"refusing to run: {plan['llm_calls']} LLM calls > {LLM_CALL_LIMIT}; ask first, then pass --yes-llm")
        return 2

    runner.run(spec, points, ctx, limit=args.limit, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
