"""Build the P2-GEN context file from saved P1-RERANK rankings.

The P1-RERANK run saved, per question, the ranked chunk ids for every config.
Chunk ids hash (document id, text), so re-parsing and re-chunking the filings
with the winning config on CPU recovers the exact texts: no GPU, no vector
index. Only filings that appear in the needed rankings are parsed.

  uv run python scripts/build_p2_contexts.py \
      --semantic-run runs/P1-RERANK/<run_id> --reranked-run runs/P1-RERANK/<run_id>

  test split (from the FINAL run):
  uv run python scripts/build_p2_contexts.py --semantic-run runs/FINAL/<id> \
      --reranked-run runs/FINAL/<id> --out results/p2_gen/test/contexts.jsonl.gz

Writes results/p2_gen/contexts.jsonl.gz: one record per question with the
question, gold answer and the context for each setup.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.corpus import build_chunks, ensure_parsed  # noqa: E402
from experiments.sweep import load_specs, resolve_base  # noqa: E402
from eval.financebench import list_pdfs, load_questions  # noqa: E402

OUT = PROJECT_ROOT / "results" / "p2_gen" / "contexts.jsonl.gz"
TOP_N = 20


def read_rankings(run_dir: Path) -> dict[str, list[dict]]:
    path = run_dir / "per_example.jsonl"
    return {row["id"]: row["retrieved"] for row in map(json.loads, path.open(encoding="utf-8"))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--semantic-run", type=Path, required=True, help="P1-RERANK run dir, no reranker")
    parser.add_argument("--reranked-run", type=Path, required=True, help="P1-RERANK run dir, bge-reranker-large")
    parser.add_argument("--out", type=Path, default=OUT, help="e.g. results/p2_gen/test/contexts.jsonl.gz")
    args = parser.parse_args()

    semantic = read_rankings(args.semantic_run)
    reranked = read_rankings(args.reranked_run)
    config = json.loads((args.reranked_run / "config.json").read_text(encoding="utf-8"))

    specs = load_specs()
    base, _ = resolve_base(specs["P1-RERANK"], specs=specs)
    base = base.with_overrides({"parse": config["parse"], "chunk": config["chunk"]})

    needed_ids: set[str] = set()
    needed_docs: set[str] = set()
    for ranking in (semantic, reranked):
        for rows in ranking.values():
            for row in rows[:TOP_N]:
                needed_ids.add(row["chunk_id"])
                needed_docs.add(row["doc_name"])

    pdfs = [pdf for pdf in list_pdfs() if pdf.stem in needed_docs]
    print(f"{len(needed_ids)} chunks from {len(pdfs)} filings")
    ensure_parsed(base.parse, pdfs=pdfs)
    chunks, _ = build_chunks(base, pdfs=pdfs)
    texts = {chunk.chunk_id: chunk for chunk in chunks if chunk.chunk_id in needed_ids}
    missing = needed_ids - set(texts)
    if missing:
        raise SystemExit(f"{len(missing)} chunk ids not reproduced; parse/chunk config differs from the run")

    def context(rows: list[dict], n: int) -> list[dict]:
        out = []
        for row in rows[:n]:
            chunk = texts[row["chunk_id"]]
            out.append({
                "doc_name": row["doc_name"],
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "relevant": row["relevant"],
                "text": chunk.text,
            })
        return out

    questions = {q.id: q for q in load_questions()}
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as file:
        for qid in sorted(reranked):
            q = questions[qid]
            record = {
                "id": qid,
                "question": q.question,
                "question_type": q.question_type,
                "gold_answer": q.answer,
                "doc_name": q.doc_name,
                "contexts": {
                    "no_context": [],
                    "oracle": [
                        {"doc_name": e.doc_name, "page_start": e.page_num, "page_end": e.page_num,
                         "relevant": True, "text": e.full_page_text or e.text}
                        for e in q.evidence
                    ],
                    "semantic_top20": context(semantic[qid], 20),
                    "large_top10": context(reranked[qid], 10),
                    "large_top20": context(reranked[qid], 20),
                },
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(PROJECT_ROOT)} ({len(reranked)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
