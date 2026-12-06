import csv
import json
from pathlib import Path

import pytest

from config.experiment import RAGConfig
from core.enums import RetrievalMethod
from core.models import DocumentChunk, RetrievalCandidate
from eval.financebench import DocInfo, Evidence, Question
from experiments.factory import Components
from experiments.index_cache import IndexHandle, IndexPlan
from experiments.runner import RunContext, Runner
from experiments.sweep import ExperimentSpec, expand
from experiments.tracking import RunLogger
from retrieval.pipeline import RetrievalPipeline


def _chunk(doc: str, page: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc}-{page}", document_id=doc, collection_name="c", text=text, contextual_text=text,
        chunk_index=page, metadata={"doc_name": doc, "page_start": page, "page_end": page, "document_id": doc, "chunk_index": page},
    )


CHUNKS = [_chunk("ACME_2020_10K", 5, "gold page"), _chunk("ACME_2020_10K", 6, "other"), _chunk("BETA_2020_10K", 5, "distractor")]


class FakeRetriever:
    def __init__(self, order: list[int]) -> None:
        self.order = order
        self.wheres = []

    def query(self, query, *, collection_name, where=None):
        self.wheres.append(where)
        return [
            RetrievalCandidate(chunk=CHUNKS[index], score=1 / rank, rank=rank, retrieval_method=RetrievalMethod.VECTOR)
            for rank, index in enumerate(self.order, start=1)
        ]


class FakeIndexCache:
    def __init__(self) -> None:
        self.ensured = []

    def ensure(self, config, *, log=print):
        self.ensured.append(config.index_key())
        return IndexHandle(chunks=CHUNKS, collection=config.collection_name, meta={"chunks": len(CHUNKS)})

    def plan(self, config):
        return IndexPlan(index_key=config.index_key(), collection=config.collection_name, parse_status="cached",
                         chunk_status="build", vector_status="build", n_chunks=1000, chunks_exact=False, est_embed_s=10.0)


class FakeFactory:
    def __init__(self) -> None:
        self.retriever = FakeRetriever([2, 0, 1])

    def build(self, config, chunks):
        return Components(pipeline=RetrievalPipeline(retriever=self.retriever), collection_name=config.collection_name, rerank_all_top_k=3)


QUESTIONS = [
    Question(id="q1", question="What was Acme revenue in FY2020?", answer="1", question_type="metrics-generated",
             question_reasoning=None, company="Acme", doc_name="ACME_2020_10K", justification="",
             evidence=(Evidence(doc_name="ACME_2020_10K", page_num=5, text="gold page"),)),
    Question(id="q2", question="Did Acme pay dividends?", answer="yes", question_type="domain-relevant",
             question_reasoning=None, company="Acme", doc_name="ACME_2020_10K", justification="",
             evidence=(Evidence(doc_name="ACME_2020_10K", page_num=9, text="not retrieved anywhere"),)),
]
CTX = RunContext(
    questions=QUESTIONS,
    doc_info={"ACME_2020_10K": DocInfo("ACME_2020_10K", "Acme", "10k", 2020), "BETA_2020_10K": DocInfo("BETA_2020_10K", "Beta", "10k", 2020)},
    dataset_commit="abc123", split="dev", seed=13,
)
SPEC = ExperimentSpec(step="T", base=None, primary_metric="evidence_recall@5",
                      sweep={"retrieve.candidates_k": [10, 20], "query.scope": ["all", "company_year"]})


def _runner(tmp_path: Path):
    logger = RunLogger(tmp_path / "runs")
    factory = FakeFactory()
    cache = FakeIndexCache()
    runner = Runner(index_cache=cache, factory=factory, logger=logger,
                    env_builder=lambda **kw: {"fake": True, **kw}, log=lambda *_: None)
    return runner, logger, factory, cache


def test_run_scores_logs_and_writes_leaderboard(tmp_path: Path) -> None:
    runner, logger, factory, _ = _runner(tmp_path)
    points = expand(SPEC, RAGConfig())
    results = runner.run(SPEC, points, CTX)
    assert len(results) == 4

    first = results[0]["metrics"]
    # q1: gold at rank 2 -> recall@1 0, recall@5 1, MRR 0.5; q2: never retrieved
    assert first["overall"]["evidence_recall@1"] == 0.0
    assert first["overall"]["evidence_recall@5"] == 0.5
    assert first["overall"]["mrr"] == pytest.approx(0.25)
    assert first["by_question_type"]["metrics-generated"]["evidence_recall@5"] == 1.0
    assert first["primary"]["metric"] == "evidence_recall@5" and len(first["primary"]["ci95"]) == 2

    rows = list(csv.DictReader((tmp_path / "runs" / "leaderboard.csv").open()))
    assert len(rows) == 4 and {r["step"] for r in rows} == {"T"}
    run_dir = tmp_path / "runs" / "T" / results[0]["run_id"]
    for name in ("config.json", "env.json", "per_example.jsonl", "metrics.json", "log.txt"):
        assert (run_dir / name).exists()
    example = json.loads((run_dir / "per_example.jsonl").read_text().splitlines()[0])
    assert example["retrieved"][1]["relevant"] is True and example["retrieved"][1]["page_start"] == 5
    assert json.loads((run_dir / "env.json").read_text())["dataset_commit"] == "abc123"

    # company_year scope extracts the filter from the question text
    assert {"company": "Acme", "year": 2020} in factory.retriever.wheres


def test_resume_skips_configs_done_for_this_split(tmp_path: Path) -> None:
    runner, logger, _, cache = _runner(tmp_path)
    points = expand(SPEC, RAGConfig())
    runner.run(SPEC, points[:2], CTX)
    cache.ensured.clear()

    results = runner.run(SPEC, points, CTX, resume=True)
    assert [r["config_hash"] for r in results] == [p.config.config_hash() for p in points[2:]]
    assert len(cache.ensured) == 2

    # a different split is not "done"
    other = RunContext(**{**CTX.__dict__, "split": "test"})
    assert len(runner.run(SPEC, points[:1], other, resume=True)) == 1
    assert len(logger.read_leaderboard()) == 5


def test_rerun_without_resume_replaces_leaderboard_row(tmp_path: Path) -> None:
    runner, logger, _, _ = _runner(tmp_path)
    points = expand(SPEC, RAGConfig())[:1]
    runner.run(SPEC, points, CTX)
    runner.run(SPEC, points, CTX)
    assert len(logger.read_leaderboard()) == 1


def test_limit_and_plan(tmp_path: Path) -> None:
    runner, _, _, _ = _runner(tmp_path)
    points = expand(SPEC, RAGConfig())
    plan = runner.plan(SPEC, points, CTX, limit=1)
    assert plan["n_questions"] == 1 and len(plan["configs"]) == 4
    assert len(plan["indexes_to_build"]) == 1  # all four share one index
    assert plan["llm_calls"] == 0
    results = runner.run(SPEC, points[:1], CTX, limit=1)
    assert results[0]["metrics"]["n"] == 1


def test_plan_marks_done_configs_and_drops_their_index(tmp_path: Path) -> None:
    runner, _, _, _ = _runner(tmp_path)
    points = expand(SPEC, RAGConfig())
    runner.run(SPEC, points, CTX)
    plan = runner.plan(SPEC, points, CTX, resume=True)
    assert all(row["status"] == "skip (done)" for row in plan["configs"])
    assert plan["indexes_to_build"] == [] and plan["est_embed_s"] == 0.0


def test_generation_stage_is_refused_for_now(tmp_path: Path) -> None:
    runner, _, _, _ = _runner(tmp_path)
    spec = ExperimentSpec(step="G", base=None, primary_metric="answer_correctness", stage="generation", set={"generate.enabled": True})
    with pytest.raises(NotImplementedError):
        runner.run(spec, expand(spec, RAGConfig()), CTX)
    assert runner.plan(spec, expand(spec, RAGConfig()), CTX)["llm_calls"] == 2 * 4
