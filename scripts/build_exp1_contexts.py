"""Build the context file for P2 experiment 1 (dev split).

Experiment 1 compares, on the 75 dev questions and with the semantic ranking of
the whole company-year filing (no reranker):
  t20  top 20 chunks
  t50  top 50 chunks
  p20  the pages of the top 20 chunks, whole
  s50  a selector call picks up to 10 of the top 50 chunks; the answer call
       reads the whole pages of the chosen chunks

The saved rankings keep only 400 characters per chunk, so the filings are
re-parsed and re-chunked on CPU to recover the exact chunk texts (chunk ids hash
the text) and the page texts.

  uv run python scripts/build_exp1_contexts.py \
      --run runs/P1-RERANK/20261208T171406Z_2fef2f1e

Writes results/p2_gen/exp1/contexts.jsonl.gz, one record per question.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.corpus import build_chunks, ensure_parsed, load_parsed  # noqa: E402
from experiments.sweep import load_specs, resolve_base  # noqa: E402
from eval.financebench import list_pdfs, load_questions  # noqa: E402

OUT = PROJECT_ROOT / "results" / "p2_gen" / "exp1" / "contexts.jsonl.gz"
NET = 50


def page_key(doc: str, page: int) -> str:
    return f"{doc}|{page}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="dev run dir: whole-scope net, no reranker")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.run / "per_example.jsonl").open(encoding="utf-8")]
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    if config["rerank"].get("model"):
        raise SystemExit("expected a run without a reranker")

    specs = load_specs()
    base, _ = resolve_base(specs["P1-RERANK"], specs=specs)
    base = base.with_overrides({"parse": config["parse"], "chunk": config["chunk"]})

    needed_ids = {r["chunk_id"] for row in rows for r in row["retrieved"][:NET]}
    needed_docs = {r["doc_name"] for row in rows for r in row["retrieved"][:NET]}
    pdfs = [pdf for pdf in list_pdfs() if pdf.stem in needed_docs]
    print(f"{len(needed_ids)} chunks from {len(pdfs)} filings")
    ensure_parsed(base.parse, pdfs=pdfs)
    chunks, _ = build_chunks(base, pdfs=pdfs)
    texts = {c.chunk_id: c.text for c in chunks if c.chunk_id in needed_ids}
    missing = needed_ids - set(texts)
    if missing:
        raise SystemExit(f"{len(missing)} chunk ids not reproduced; parse/chunk config differs from the run")
    page_text = {doc: load_parsed(base.parse, doc).pages for doc in needed_docs}

    questions = {q.id: q for q in load_questions()}
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as file:
        for row in sorted(rows, key=lambda r: r["id"]):
            q = questions[row["id"]]
            top = []
            pages: dict[str, str] = {}
            for rank, r in enumerate(row["retrieved"][:NET], start=1):
                top.append({
                    "cid": f"C{rank}", "doc_name": r["doc_name"], "page_start": r["page_start"],
                    "page_end": r["page_end"], "score": r["score"], "relevant": r["relevant"],
                    "text": texts[r["chunk_id"]],
                })
                for page in range(r["page_start"], r["page_end"] + 1):
                    doc_pages = page_text[r["doc_name"]]
                    if 0 <= page < len(doc_pages):
                        pages.setdefault(page_key(r["doc_name"], page), doc_pages[page])
            evidence = sorted({page_key(e.doc_name, e.page_num) for e in q.evidence})
            record = {
                "id": q.id, "question": q.question, "question_type": q.question_type,
                "gold_answer": q.answer, "doc_name": q.doc_name, "evidence_pages": evidence,
                "top50": top, "pages": pages,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(PROJECT_ROOT)} ({len(rows)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
