"""Run sweep points over a question split and log everything.

Retrieval stage only for now: generation/judging slot in later (stage=generation
specs are planned in --dry-run but refused at run time).
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from config.experiment import RAGConfig
from eval.financebench import DocInfo, Question, extract_scope, is_relevant, resolve_scope
from eval.metrics.retrieval_metrics import (
    RECALL_KS,
    RankedHit,
    aggregate,
    bootstrap_ci,
    percentile,
    question_metrics,
)
from experiments import estimates
from experiments.corpus import parse_key
from experiments.index_cache import IndexCache, IndexPlan
from experiments.sweep import ExperimentSpec, SweepPoint
from experiments.tracking import ExperimentLogger

Log = Callable[[str], None]

RETRIEVAL_METRIC_KEYS = (
    [f"evidence_recall@{k}" for k in RECALL_KS]
    + [f"page_hit@{k}" for k in RECALL_KS]
    + ["mrr", "ndcg@10", "context_precision@final", "evidence_recall@final", "evidence_recall@net"]
)
# Generation stage: 1 generator call per answered question + judge calls
# (answer_correctness, faithfulness, answer_relevance).
JUDGE_CALLS_PER_ANSWER = 3
QUERY_OVERHEAD_S = {"vector": 0.15, "bm25": 2.3, "hybrid": 2.5}  # s/query, measured on 260k chunks, CPU


@dataclass
class RunContext:
    questions: list[Question]
    doc_info: dict[str, DocInfo]
    dataset_commit: str
    split: str
    seed: int


class Runner:
    def __init__(
        self,
        *,
        index_cache: IndexCache,
        factory,
        logger: ExperimentLogger,
        env_builder: Callable[..., dict[str, Any]],
        log: Log = print,
    ) -> None:
        self.index_cache = index_cache
        self.factory = factory
        self.logger = logger
        self.env_builder = env_builder
        self.log = log

    # ------------------------------------------------------------ planning

    def plan(
        self,
        spec: ExperimentSpec,
        points: list[SweepPoint],
        ctx: RunContext,
        *,
        limit: int | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        n_questions = min(limit, len(ctx.questions)) if limit else len(ctx.questions)
        indexes: dict[str, IndexPlan] = {}
        parse_keys: dict[str, str] = {}
        rows = []
        for point in points:
            config = point.config
            done = resume and self.logger.is_done(spec.step, config.config_hash(), ctx.split)
            key = config.index_key()
            if key not in indexes:
                indexes[key] = self.index_cache.plan(config)
            indexes[key].configs.append(config.config_hash())
            plan = indexes[key]
            parse_keys[key] = parse_key(config.parse)
            mean_chars = estimates.estimate_chunks(config, estimates.CorpusStats.load(None))[1]
            query_s = n_questions * (
                QUERY_OVERHEAD_S[config.retrieve.mode]
                + estimates.rerank_seconds_per_query(config, mean_chars)
            )
            llm_calls = n_questions * (1 + JUDGE_CALLS_PER_ANSWER) if config.generate.enabled else 0
            rows.append({
                "config_hash": config.config_hash(),
                "label": point.label,
                "index_key": key,
                "status": "skip (done)" if done else "run",
                "est_query_s": 0.0 if done else query_s,
                "llm_calls": 0 if done else llm_calls,
            })

        # An index is only built if at least one config that needs it will run.
        will_run = {row["index_key"] for row in rows if row["status"] == "run"}
        parse_by_config: dict[str, float] = {}  # parse caches are shared: count each once
        for key, plan in indexes.items():
            if key not in will_run:
                plan.est_embed_s = 0.0
                continue
            if plan.parse_status == "parse":
                parse_by_config[parse_keys[key]] = plan.est_parse_s
        parse_s = sum(parse_by_config.values())

        build = [plan for key, plan in indexes.items() if key in will_run and plan.to_build]
        reuse = [plan for key, plan in indexes.items() if key in will_run and not plan.to_build]
        return {
            "step": spec.step,
            "split": ctx.split,
            "n_questions": n_questions,
            "configs": rows,
            "indexes": indexes,
            "indexes_to_build": build,
            "indexes_to_reuse": reuse,
            "llm_calls": sum(row["llm_calls"] for row in rows),
            "est_seconds": parse_s
            + sum(plan.est_embed_s for plan in build)
            + sum(row["est_query_s"] for row in rows),
            "est_parse_s": parse_s,
            "est_embed_s": sum(plan.est_embed_s for plan in build),
        }

    # ------------------------------------------------------------ running

    def run(
        self,
        spec: ExperimentSpec,
        points: list[SweepPoint],
        ctx: RunContext,
        *,
        limit: int | None = None,
        resume: bool = False,
    ) -> list[dict[str, Any]]:
        if spec.stage != "retrieval" or any(point.config.generate.enabled for point in points):
            raise NotImplementedError("Generation stage is not wired yet; retrieval steps only.")

        questions = ctx.questions[:limit] if limit else ctx.questions
        results = []
        for number, point in enumerate(points, start=1):
            config = point.config
            if resume and self.logger.is_done(spec.step, config.config_hash(), ctx.split):
                self.log(f"[{number}/{len(points)}] skip {config.config_hash()} ({point.label}): already done")
                continue
            self.log(f"[{number}/{len(points)}] {spec.step} {config.config_hash()} :: {point.label}")
            results.append(self.run_point(spec, point, ctx, questions))
        return results

    def run_point(
        self,
        spec: ExperimentSpec,
        point: SweepPoint,
        ctx: RunContext,
        questions: list[Question],
    ) -> dict[str, Any]:
        config = point.config
        handle = self.index_cache.ensure(config, log=self.log)
        components = self.factory.build(config, handle.chunks)
        companies = sorted({info.company for info in ctx.doc_info.values()})

        env = self.env_builder(
            split=ctx.split,
            seed=ctx.seed,
            dataset_commit=ctx.dataset_commit,
            extra={"index_key": config.index_key(), "index_meta": handle.meta, "n_questions": len(questions)},
        )
        run_id = self.logger.start_run(
            step=spec.step,
            config=config.model_dump(mode="json"),
            env=env,
            config_hash=config.config_hash(),
        )
        self.logger.log_text(run_id, f"label: {point.label}")

        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        for question in questions:
            where = _scope_filter(config, question, companies, list(ctx.doc_info.values()))
            started = time.perf_counter()
            result = components.pipeline.query(
                question.question,
                collection_name=components.collection_name,
                where=where or None,
                rerank_top_k=components.rerank_all_top_k,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)

            record = score_question(question, result.candidates, final_k=config.final_k)
            record.update({
                "latency_ms": round(latency_ms, 1),
                "scope": where,
                "scope_contains_gold": _scope_contains_gold(where, question, ctx.doc_info),
                "confidence": result.confidence,
            })
            self.logger.log_example(run_id, record)
            rows.append(record)

        metrics = summarize(rows, latencies, spec.primary_metric, n_chunks=len(handle.chunks))
        self.logger.log_text(run_id, f"{spec.primary_metric}={metrics['primary']['value']:.4f} CI={metrics['primary']['ci95']}")
        self.logger.end_run(
            run_id,
            metrics=metrics,
            leaderboard_row={
                "step": spec.step,
                "split": ctx.split,
                "config_hash": config.config_hash(),
                "index_key": config.index_key(),
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "label": point.label,
                "n": len(rows),
                "primary_metric": spec.primary_metric,
                "primary_value": metrics["primary"]["value"],
                "primary_ci_low": metrics["primary"]["ci95"][0],
                "primary_ci_high": metrics["primary"]["ci95"][1],
                **metrics["overall"],
                "latency_p50_ms": metrics["latency_ms"]["p50"],
                "latency_p95_ms": metrics["latency_ms"]["p95"],
                "chunks": metrics["chunks"],
            },
        )
        self.log(f"  {spec.primary_metric}={metrics['primary']['value']:.3f} CI95={tuple(round(v, 3) for v in metrics['primary']['ci95'])} p95={metrics['latency_ms']['p95']:.0f}ms")
        return {"run_id": run_id, "config_hash": config.config_hash(), "metrics": metrics}


# ------------------------------------------------------------ scoring helpers


def score_question(question: Question, candidates, *, final_k: int) -> dict[str, Any]:
    evidence_pages = defaultdict(set)
    for item in question.evidence:
        evidence_pages[item.doc_name].add(item.page_num)

    hits: list[RankedHit] = []
    retrieved = []
    for candidate in sorted(candidates, key=lambda value: value.rank):
        chunk = candidate.chunk
        meta = chunk.metadata
        doc_name = str(meta.get("doc_name", ""))
        page_start = int(meta.get("page_start", -1))
        page_end = int(meta.get("page_end", -1))
        flags = tuple(
            is_relevant(
                question.evidence,
                doc_name=doc_name,
                page_start=page_start,
                page_end=page_end,
                chunk_text=chunk.text,
            )
        )
        page_hit = any(page_start <= page <= page_end for page in evidence_pages.get(doc_name, ()))
        hits.append(RankedHit(relevant_to=flags, page_hit=page_hit))
        retrieved.append({
            "rank": candidate.rank,
            "chunk_id": chunk.chunk_id,
            "doc_name": doc_name,
            "page_start": page_start,
            "page_end": page_end,
            "score": round(float(candidate.score), 5),
            "method": candidate.retrieval_method.value,
            "relevant": any(flags),
            "relevant_to": list(flags),
            "page_hit": page_hit,
            # big nets: keep previews only where they get read
            **({"text": chunk.text[:400]} if candidate.rank <= 20 or any(flags) else {}),
        })

    return {
        "id": question.id,
        "question": question.question,
        "question_type": question.question_type,
        "gold_answer": question.answer,
        "doc_name": question.doc_name,
        "evidence": [{"doc_name": item.doc_name, "page": item.page_num} for item in question.evidence],
        "final_k": final_k,
        "retrieved": retrieved,
        "metrics": question_metrics(hits, n_evidence=len(question.evidence), final_k=final_k),
    }


def summarize(
    rows: list[dict[str, Any]],
    latencies: list[float],
    primary_metric: str,
    *,
    n_chunks: int,
) -> dict[str, Any]:
    keys = [key for key in RETRIEVAL_METRIC_KEYS if rows and key in rows[0]["metrics"]]
    summary = aggregate(rows, metric_keys=keys, group_key="question_type")
    primary_values = [row["metrics"][primary_metric] for row in rows]
    return {
        **summary,
        "primary": {
            "metric": primary_metric,
            "value": summary["overall"].get(primary_metric, 0.0),
            "ci95": list(bootstrap_ci(primary_values)),
        },
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "chunks": n_chunks,
        "scope_contains_gold_rate": (
            sum(1 for row in rows if row.get("scope_contains_gold")) / len(rows) if rows else 0.0
        ),
    }


def _scope_filter(config: RAGConfig, question: Question, companies: list[str], docs: list[DocInfo]) -> dict[str, Any]:
    if config.query.scope == "all":
        return {}
    return resolve_scope(extract_scope(question.question, companies), docs)


def _scope_contains_gold(where: dict[str, Any], question: Question, doc_info: dict[str, DocInfo]) -> bool:
    info = doc_info.get(question.doc_name)
    if info is None:
        return False
    return all(
        (key == "company" and value == info.company) or (key == "year" and value == info.year)
        for key, value in where.items()
    )
