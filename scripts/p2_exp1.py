"""P2 experiment 1 (dev): which basket gives Flash-Lite the most correct, checkable answers.

Setups, all on the semantic ranking of the whole company-year filing:
  t20  top 20 chunks             t50  top 50 chunks
  p20  whole pages of the top 20 chunks
  s50  selector call keeps up to 10 of the top 50 chunks; the answer call reads
       the whole pages of the kept chunks; nothing kept = "not found"

Every answer uses the cited JSON prompt below, is checked by p2_checks (quote,
number and calculation rules, confidence tier) and judged by the same J2 judge
as P2-GEN. Each call logs its pure call time and token counts. Resumable: only
missing work is done, and a spent daily quota stops cleanly.

Run by run_p2_gen.py when results/p2_gen/exp1/contexts.jsonl.gz exists.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
import time
from pathlib import Path

from p2_checks import check_answer

EXP_DIR = Path(__file__).resolve().parent.parent / "results" / "p2_gen" / "exp1"
CONTEXTS = EXP_DIR / "contexts.jsonl.gz"
SELECTIONS = EXP_DIR / "selections.jsonl"
GENERATIONS = EXP_DIR / "generations.jsonl"
JUDGEMENTS = EXP_DIR / "judgements.jsonl"
SETUPS = ["t20", "t50", "p20", "s50"]
PROMPT_VERSION = "E2"  # E2: support quotes for statements; E1 answers (14) were discarded
SELECT_CAP = 10
SEARCH_SECONDS = 0.4  # measured median of the whole-scope semantic search (P1-RERANK)
PRICE_IN, PRICE_OUT = 0.30, 2.50  # USD per 1M tokens, Gemini 3.5 Flash-Lite list price (third-party trackers)

SELECT_PROMPT = """You pick the passages needed to answer a question about a company filing.

Question: {question}

Passages:
{passages}

Return JSON only: {{"keep": [passage numbers]}}
- Keep every passage that holds a figure or statement needed for the answer, most useful first, at most {cap}.
- For a calculation, keep the passages with each input.
- If no passage holds what is needed, return {{"keep": []}}."""

ANSWER_PROMPT = """You are a financial analyst answering a question about a company's filing, using only the sources below.

{sources}

Question: {question}

Return JSON only, with the fields in this order:
{{
  "working": "brief reasoning: where the figures are and how you get the answer",
  "answer_kind": "figure | calculation | judgement | not_found",
  "answer": "the answer as one or two sentences for the reader",
  "figures": [{{"value": "the number as used, e.g. 1,577", "unit": "e.g. USD millions, %",
               "source": "source id, e.g. P3 or C12",
               "quote": "words copied exactly from that source that contain the number (max 40 words); for a table row, the row label and the number"}}],
  "support": [{{"source": "source id", "quote": "a sentence copied exactly from that source that supports the answer (max 40 words)"}}],
  "calculation": {{"formula": "arithmetic on letters, e.g. (a - b) / b * 100",
                  "inputs": {{"a": "figures[0]", "b": "figures[1]"}},
                  "result": "the result as written in the answer"}}
}}
Rules:
- answer_kind: "figure" for a number read directly from a source; "calculation" for a number you computed; "judgement" for a conclusion or assessment; "not_found" if the sources do not contain what is needed.
- List every figure the answer relies on, each with its exact quote. Never use a number that is not in the sources.
- "support" holds the statements (not figures) the answer relies on, copied exactly; required for a judgement, otherwise [] if none.
- "calculation" is required for answer_kind "calculation" and null otherwise.
- You may use general financial knowledge to interpret figures (for example which metrics suit a bank), but not to supply them.
- For not_found, set "answer" to say what is missing, "figures" and "support" to [] and "calculation" to null."""


def load() -> list[dict]:
    with gzip.open(CONTEXTS, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def pages_for(chunks: list[dict], q: dict) -> list[tuple[str, int, str]]:
    seen, out = set(), []
    for chunk in chunks:
        for page in range(chunk["page_start"], chunk["page_end"] + 1):
            key = f"{chunk['doc_name']}|{page}"
            if key in q["pages"] and key not in seen:
                seen.add(key)
                out.append((chunk["doc_name"], page, q["pages"][key]))
    return out


def build_sources(setup: str, q: dict, kept: list[int] | None) -> tuple[dict[str, str], list[str], str]:
    """id -> text, the evidence-page keys each source covers (for scoring), and the prompt block."""
    if setup in ("t20", "t50"):
        chunks = q["top50"][:20 if setup == "t20" else 50]
        sources = {c["cid"]: c["text"] for c in chunks}
        covered = [f"{c['doc_name']}|{p}" for c in chunks for p in range(c["page_start"], c["page_end"] + 1)]
        block = "\n\n".join(f"[{c['cid']}] {c['doc_name']}, page {c['page_start']}\n{c['text'].strip()}" for c in chunks)
        return sources, covered, block
    chunks = q["top50"][:20] if setup == "p20" else [q["top50"][i - 1] for i in (kept or [])]
    pages = pages_for(chunks, q)
    sources = {f"P{i}": text for i, (_, _, text) in enumerate(pages, start=1)}
    covered = [f"{doc}|{page}" for doc, page, _ in pages]
    block = "\n\n".join(f"[P{i}] {doc}, page {page}\n{text.strip()}" for i, (doc, page, text) in enumerate(pages, start=1))
    return sources, covered, block


def parse_json(raw: str) -> dict | None:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def parse_keep(raw: str, n: int) -> list[int] | None:
    parsed = parse_json(raw)
    values = parsed.get("keep") if parsed else None
    if values is None:
        return None
    kept = []
    for value in values if isinstance(values, list) else []:
        try:
            number = int(str(value).strip().lstrip("[C").rstrip("]"))
        except ValueError:
            continue
        if 1 <= number <= n and number not in kept:
            kept.append(number)
    return kept[:SELECT_CAP]


def retrieval_signals(q: dict) -> dict:
    scores = [c["score"] for c in q["top50"]]
    if not scores:
        return {"top_score": None, "gap": None, "near_top": 0}
    return {"top_score": scores[0], "gap": round(scores[0] - scores[1], 5) if len(scores) > 1 else None,
            "near_top": sum(1 for s in scores if s >= scores[0] - 0.05)}


def run_selection(g, questions: list[dict], deadline: float) -> bool:
    done = {row["id"] for row in g.read_jsonl(SELECTIONS)}
    todo = [q for q in questions if q["id"] not in done]
    limiter = g.Limiter(**g.LIMITS["gemini"])
    g.log(f"exp1 selection: {len(done)} done, {len(todo)} to do")
    for q in todo:
        if time.monotonic() > deadline:
            return False
        n = len(q["top50"])
        record = {"id": q["id"], "kept": [], "calls": [], "raw": "", "at": g.now()}
        if n:
            passages = "\n\n".join(f"[{i}] {c['doc_name']}, page {c['page_start']}\n{c['text'].strip()}"
                                   for i, c in enumerate(q["top50"], start=1))
            prompt = SELECT_PROMPT.format(question=q["question"], passages=passages, cap=SELECT_CAP)
            kept = None
            for _ in range(2):  # one retry if the output can't be read
                try:
                    raw, _ = g.call_gemini(prompt, limiter, max_output=1000, json_output=True)
                except g.DailyQuotaExhausted:
                    g.log("Gemini daily quota spent; exp1 continues on the next run")
                    return False
                except RuntimeError as error:
                    g.log(f"  selector call failed ({str(error)[:120]}); retry next run")
                    return False
                record["calls"].append(dict(g.LAST_CALL))
                record["raw"] = raw[:2000]
                kept = parse_keep(raw, n)
                if kept is not None:
                    break
            record["kept"] = kept or []
            record["unparseable"] = kept is None
        g.append_jsonl(SELECTIONS, record)
    return True


def run_generation(g, questions: list[dict], deadline: float) -> bool:
    selections = {row["id"]: row for row in g.read_jsonl(SELECTIONS)}
    done = {(r["id"], r["setup"]) for r in g.read_jsonl(GENERATIONS)}
    todo = [(s, q) for s in SETUPS for q in questions if (q["id"], s) not in done and (s != "s50" or q["id"] in selections)]
    limiter = g.Limiter(**g.LIMITS["gemini"])
    g.log(f"exp1 generation: {len(done)} done, {len(todo)} to do ({g.GEN_MODEL})")
    for number, (setup, q) in enumerate(todo, start=1):
        if time.monotonic() > deadline:
            return False
        selection = selections.get(q["id"]) if setup == "s50" else None
        kept = selection["kept"] if selection else None
        sources, covered, block = build_sources(setup, q, kept)
        calls = list(selection["calls"]) if selection else []
        if not sources:  # nothing retrieved, or the selector kept nothing: abstain without a call
            raw, parsed = "", {"answer_kind": "not_found", "answer": "The sources do not contain this information.",
                               "figures": [], "support": [], "calculation": None}
        else:
            prompt = ANSWER_PROMPT.format(sources=block, question=q["question"])
            try:
                raw, _ = g.call_gemini(prompt, limiter, max_output=3000, json_output=True)
            except g.DailyQuotaExhausted:
                g.log("Gemini daily quota spent; exp1 continues on the next run")
                return False
            except RuntimeError as error:
                g.log(f"  answer call failed ({str(error)[:120]}); retry next run")
                return False
            calls.append(dict(g.LAST_CALL))
            parsed = parse_json(raw)
        check = check_answer(parsed, sources)
        answer = (parsed or {}).get("answer") or raw[-1500:]
        g.append_jsonl(GENERATIONS, {
            "id": q["id"], "setup": setup, "model": g.GEN_MODEL, "prompt_version": PROMPT_VERSION,
            "answer": str(answer), "kind": (parsed or {}).get("answer_kind"), "parsed": parsed, "raw": raw[:6000],
            "sources": len(sources), "kept": kept, "calls": calls,
            "evidence_in_context": any(key in covered for key in q["evidence_pages"]),
            "tier": check["tier"], "check_reason": check["reason"], "calc": check["calc"],
            "figure_checks": [{k: f.get(k) for k in ("value", "source", "quote_status", "number_status")} for f in check["figures"]],
            "signals": retrieval_signals(q), "at": g.now(),
        })
        if number % 10 == 0 or number == len(todo):
            g.log(f"  exp1 generated {number}/{len(todo)}")
    return True


def run_judging(g, questions: list[dict], deadline: float) -> bool:
    by_id = {q["id"]: q for q in questions}
    done = {(r["id"], r["setup"]) for r in g.read_jsonl(JUDGEMENTS) if r.get("judge_version") == g.JUDGE_VERSION}
    todo = [r for r in g.read_jsonl(GENERATIONS) if (r["id"], r["setup"]) not in done]
    limiter = g.Limiter(**g.LIMITS["groq"])
    g.log(f"exp1 judging: {len(done)} done, {len(todo)} to do")
    for gen in todo:
        if time.monotonic() > deadline:
            return False
        q = by_id[gen["id"]]
        base = {"id": gen["id"], "setup": gen["setup"], "judge_version": g.JUDGE_VERSION, "at": g.now()}
        if gen["kind"] != "not_found" and g.numeric_match(q["gold_answer"], gen["answer"]):
            g.append_jsonl(JUDGEMENTS, {**base, "method": "numeric", "verdict": "correct"})
            continue
        prompt = g.JUDGE_PROMPT.format(question=q["question"], gold=q["gold_answer"], answer=gen["answer"][-2500:])
        try:
            raw, tokens = g.call_groq(prompt, limiter)
        except g.DailyQuotaExhausted:
            g.log("judge daily quota spent; exp1 judging continues on the next run")
            return False
        except RuntimeError as error:
            g.log(f"judge unavailable ({str(error)[:120]}); continues on the next run")
            return False
        parsed = parse_json(raw) or {}
        verdict = str(parsed.get("verdict", "")).lower().strip()
        if verdict not in {"correct", "partial", "incorrect", "refused"}:
            continue
        g.append_jsonl(JUDGEMENTS, {**base, "method": "llm", "judge_model": g.JUDGE_MODEL, "verdict": verdict,
                                    "reason": str(parsed.get("reason", ""))[:300], "tokens": tokens})
    return True


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def summarize(g, questions: list[dict]) -> dict:
    gens = {(r["id"], r["setup"]): r for r in g.read_jsonl(GENERATIONS)}
    judged = {(r["id"], r["setup"]): r for r in g.read_jsonl(JUDGEMENTS) if r.get("judge_version") == g.JUDGE_VERSION}
    out: dict = {"updated": g.now(), "generator": g.GEN_MODEL, "judge": g.JUDGE_MODEL, "questions": len(questions), "setups": {}}
    rows = []
    for setup in SETUPS:
        items = [(gens[(q["id"], setup)], judged.get((q["id"], setup))) for q in questions if (q["id"], setup) in gens]
        done = [(gen, j) for gen, j in items if j]
        ok = lambda j: j["verdict"] == "correct"  # noqa: E731
        seconds = [SEARCH_SECONDS + sum(c.get("seconds") or 0 for c in gen["calls"]) for gen, _ in items]
        tin = [sum(c.get("input_tokens") or 0 for c in gen["calls"]) for gen, _ in items]
        tout = [sum((c.get("output_tokens") or 0) + (c.get("thinking_tokens") or 0) for c in gen["calls"]) for gen, _ in items]
        answered = [(gen, j) for gen, j in done if gen["tier"] != "not_found"]
        tiers: dict = {}
        for gen, j in done:
            t = tiers.setdefault(gen["tier"], {"n": 0, "correct": 0})
            t["n"] += 1
            t["correct"] += ok(j)
        for t in tiers.values():
            t["accuracy"] = _pct(t["correct"], t["n"])
        ev_in = [(gen, j) for gen, j in done if gen["evidence_in_context"]]
        ev_out = [(gen, j) for gen, j in done if not gen["evidence_in_context"]]
        stats = {
            "generated": len(items), "judged": len(done),
            "accuracy": _pct(sum(ok(j) for _, j in done), len(done)),
            "coverage": _pct(len(answered), len(done)),
            "accuracy_answered": _pct(sum(ok(j) for _, j in answered), len(answered)),
            "evidence_in_context": _pct(sum(gen["evidence_in_context"] for gen, _ in items), len(items)),
            "accuracy_evidence_in": _pct(sum(ok(j) for _, j in ev_in), len(ev_in)),
            "accuracy_evidence_out": _pct(sum(ok(j) for _, j in ev_out), len(ev_out)),
            "seconds_median": round(statistics.median(seconds), 2) if seconds else None,
            "seconds_p95": round(sorted(seconds)[max(0, int(0.95 * len(seconds)) - 1)], 2) if seconds else None,
            "input_tokens_mean": round(statistics.mean(tin)) if tin else None,
            "output_tokens_mean": round(statistics.mean(tout)) if tout else None,
            "usd_per_question": round((statistics.mean(tin) * PRICE_IN + statistics.mean(tout) * PRICE_OUT) / 1e6, 5) if tin else None,
            "tiers": tiers,
        }
        if setup == "s50":
            sel = [gen for gen, _ in items]
            stats["selector_kept_mean"] = round(statistics.mean(len(g_["kept"] or []) for g_ in sel), 1) if sel else None
            stats["selector_kept_none"] = sum(1 for g_ in sel if not g_["kept"])
        out["setups"][setup] = stats
        for gen, j in items:
            rows.append({"id": gen["id"], "setup": setup, "verdict": j["verdict"] if j else "", "tier": gen["tier"],
                         "kind": gen["kind"], "evidence_in_context": gen["evidence_in_context"],
                         "seconds": round(SEARCH_SECONDS + sum(c.get("seconds") or 0 for c in gen["calls"]), 2),
                         "input_tokens": sum(c.get("input_tokens") or 0 for c in gen["calls"]),
                         "check_reason": gen["check_reason"], "answer": gen["answer"][:300]})
    out["complete"] = all(s["judged"] == len(questions) for s in out["setups"].values()) and len(out["setups"]) == len(SETUPS)
    (EXP_DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (EXP_DIR / "per_question.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)
    return out


def run(g, deadline: float, summary_only: bool = False) -> bool:
    questions = load()
    g.log("== results/p2_gen/exp1")
    if not summary_only:
        if run_selection(g, questions, deadline):
            if run_generation(g, questions, deadline):
                run_judging(g, questions, deadline)
    out = summarize(g, questions)
    for setup, s in out["setups"].items():
        g.log(f"exp1 {setup:4s} generated {s['generated']:3d} judged {s['judged']:3d} accuracy {s['accuracy']} "
              f"coverage {s['coverage']} median {s['seconds_median']}s tokens {s['input_tokens_mean']}")
    return out["complete"]
