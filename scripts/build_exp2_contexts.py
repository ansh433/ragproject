"""Build the context file for P2 experiment 2 (dev or test).

Like build_exp1_contexts.py, but keeps the top 200 chunks of the semantic ranking
(whole company-year filing, no reranker) and repairs questions whose scope
matched no filing: with the scope fallback (eval.financebench.resolve_scope) the
filing is searched here on CPU with the same embedding model, query instruction
and chunking as the Kaggle run.

  uv run python scripts/build_exp2_contexts.py \
      --run runs/P1-RERANK/20261208T171406Z_2fef2f1e --out results/p2_gen/exp2/contexts.jsonl.gz

Each record: id, question, question_type, gold_answer, doc_name, evidence_pages,
top (ranked chunks: cid C1.., doc_name, page_start, page_end, score, text),
pages ("doc|page" -> text, for every page the top chunks touch), rescoped.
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
from eval.financebench import extract_scope, list_pdfs, load_doc_info, load_questions, resolve_scope  # noqa: E402

NET = 200


def page_key(doc: str, page: int) -> str:
    return f"{doc}|{page}"


def research(question: str, docs: list[str], base, config: dict) -> list[dict]:
    """Rank every chunk of `docs` for `question` (cosine on normalised bge vectors)."""
    from sentence_transformers import SentenceTransformer
    import numpy as np

    pdfs = [pdf for pdf in list_pdfs() if pdf.stem in docs]
    ensure_parsed(base.parse, pdfs=pdfs)
    chunks, _ = build_chunks(base, pdfs=pdfs)
    model = SentenceTransformer(config["embed"]["model"], device="cpu")
    instruction = "Represent this sentence for searching relevant passages: " if config["embed"]["query_instruction"] else ""
    vectors = model.encode([c.contextual_text for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    query = model.encode([instruction + question], normalize_embeddings=True)[0]
    scores = vectors @ query
    order = np.argsort(-scores)
    return [{"chunk_id": chunks[i].chunk_id, "doc_name": str(chunks[i].metadata.get("doc_name", "")),
             "page_start": int(chunks[i].metadata.get("page_start", -1)), "page_end": int(chunks[i].metadata.get("page_end", -1)),
             "score": round(float(scores[i]), 5), "text": chunks[i].text} for i in order]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run dir: whole-scope net, no reranker")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.run / "per_example.jsonl").open(encoding="utf-8")]
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    if config["rerank"].get("model"):
        raise SystemExit("expected a run without a reranker")
    specs = load_specs()
    base, _ = resolve_base(specs["P1-RERANK"], specs=specs)
    base = base.with_overrides({"parse": config["parse"], "chunk": config["chunk"]})
    doc_info = load_doc_info()
    companies = sorted({info.company for info in doc_info.values()})

    # Questions whose scope matched no filing: search the fallback filing(s) here.
    repaired: dict[str, list[dict]] = {}
    for row in rows:
        if row["retrieved"]:
            continue
        scope = resolve_scope(extract_scope(row["question"], companies), list(doc_info.values()))
        docs = [d for d, info in doc_info.items()
                if all((k == "company" and v == info.company) or (k == "year" and v == info.year) for k, v in scope.items())]
        print(f"re-searching {row['id']}: scope {row['scope']} -> {scope}, {len(docs)} filings")
        repaired[row["id"]] = research(row["question"], docs, base, config)[:NET]

    needed_ids = {r["chunk_id"] for row in rows for r in row["retrieved"][:NET]}
    needed_docs = {r["doc_name"] for row in rows for r in row["retrieved"][:NET]} | {r["doc_name"] for v in repaired.values() for r in v}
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
            ranked = repaired.get(row["id"]) or [{**r, "text": texts[r["chunk_id"]]} for r in row["retrieved"][:NET]]
            top, pages = [], {}
            for rank, r in enumerate(ranked, start=1):
                top.append({"cid": f"C{rank}", "doc_name": r["doc_name"], "page_start": r["page_start"],
                            "page_end": r["page_end"], "score": r["score"], "text": r["text"]})
                for page in range(r["page_start"], r["page_end"] + 1):
                    doc_pages = page_text[r["doc_name"]]
                    if 0 <= page < len(doc_pages):
                        pages.setdefault(page_key(r["doc_name"], page), doc_pages[page])
            record = {
                "id": q.id, "question": q.question, "question_type": q.question_type, "gold_answer": q.answer,
                "doc_name": q.doc_name, "evidence_pages": sorted({page_key(e.doc_name, e.page_num) for e in q.evidence}),
                "top": top, "pages": pages, "rescoped": row["id"] in repaired,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
