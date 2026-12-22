"""Regression gate: the app's answer pipeline on 20 fixed dev questions must stay correct.

Runs app.pipeline (selector, cited answer, checks, re-ask) on the first 20 dev
questions, with the stored search results of experiment 2 standing in for the
index (so CI needs no PDFs or embedding model), and judges each answer with the
P2 judge (Groq, J2). Fails (exit 1) when fewer than THRESHOLD are correct.

On these 20 questions the evaluated setup C scored 13 correct; the threshold
allows two questions of run-to-run noise.

  GEMINI_API_KEY=... GROQ_API_KEY=... uv run python scripts/eval_gate.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.config import Settings  # noqa: E402
from app.llm import GeminiClient  # noqa: E402
from app.pipeline import Pipeline, parse_json  # noqa: E402

CONTEXTS = ROOT / "results" / "p2_gen" / "exp2" / "contexts.jsonl.gz"
REPORT = ROOT / "eval_gate_report.json"
N_QUESTIONS, THRESHOLD, REFERENCE = 20, 11, 13


class StoredIndex:
    """The search results experiment 2 recorded (whole filing ranked, top 200), with their pages."""

    def __init__(self, records: list[dict]):
        self.by_question = {r["question"]: r for r in records}
        self.pages_by_doc: dict[str, dict[int, str]] = {}
        for r in records:
            for key, text in r["pages"].items():
                doc, page = key.rsplit("|", 1)
                self.pages_by_doc.setdefault(doc, {})[int(page)] = text
        self.doc_info, self.pdfs = {}, {}

    def is_indexed(self, doc):
        return True

    def ingest(self, docs, log=print):
        return []

    def search(self, question, docs, k):
        return self.by_question[question]["top"][:k]

    def pages(self, doc):
        known = self.pages_by_doc.get(doc, {})
        return [known.get(i, "") for i in range(max(known, default=-1) + 1)]


class GatePipeline(Pipeline):
    def scope(self, question, company, year, allowed):
        record = self.index.by_question[question]
        return {"company": "stored", "question_id": record["id"]}, sorted({c["doc_name"] for c in record["top"][:5]})


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY") or not os.environ.get("GROQ_API_KEY"):
        print("eval gate skipped: GEMINI_API_KEY and GROQ_API_KEY are needed")
        return 0
    import run_p2_gen as judge  # the P2 judge: prompt J2, numeric pre-check, Groq client

    with gzip.open(CONTEXTS, "rt", encoding="utf-8") as file:
        records = sorted((json.loads(line) for line in file), key=lambda r: r["id"])[:N_QUESTIONS]
    settings = Settings(api_keys={})
    pipeline = GatePipeline(settings, StoredIndex(records), GeminiClient(settings.gemini_keys, settings.gen_model))
    limiter = judge.Limiter(**judge.LIMITS["groq"])

    rows = []
    for r in records:
        answer = pipeline.answer(r["question"])
        if answer["answer_kind"] != "not_found" and judge.numeric_match(r["gold_answer"], answer["answer"]):
            verdict = "correct"
        else:
            raw, _ = judge.call_groq(judge.JUDGE_PROMPT.format(question=r["question"], gold=r["gold_answer"],
                                                               answer=answer["answer"][-2500:]), limiter)
            verdict = str((parse_json(raw) or {}).get("verdict", "unreadable")).lower()
        rows.append({"id": r["id"], "verdict": verdict, "label": answer["label"], "seconds": answer["trace"]["total_seconds"],
                     "cost_usd": answer["trace"]["cost_usd"], "answer": answer["answer"][:200]})
        print(f"{r['id']}  {verdict:9s} {answer['label']:13s} {answer['trace']['total_seconds']:5.1f}s")

    correct = sum(row["verdict"] == "correct" for row in rows)
    confident_wrong = sum(row["verdict"] != "correct" and row["label"] in {"verified", "analysis"} for row in rows)
    report = {"correct": correct, "of": len(rows), "threshold": THRESHOLD, "reference_setup_c": REFERENCE,
              "confidently_wrong": confident_wrong, "passed": correct >= THRESHOLD, "rows": rows}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{correct}/{len(rows)} correct (threshold {THRESHOLD}, setup C scored {REFERENCE}); "
          f"{confident_wrong} confidently wrong -> {'PASS' if report['passed'] else 'FAIL'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
