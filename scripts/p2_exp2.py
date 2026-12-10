"""P2 experiment 2 (dev, final experiment): can Flash-Lite get closer to the oracle,
and say "Not confirmed" instead of being confidently wrong?

Setups (75 dev questions, semantic ranking of the whole company-year filing,
scope fallback for filings dated after the question's year):
  A  t50 from experiment 1 (prompt E2), re-checked with the current checker. No calls.
  B  t50, prompt E3, then check-then-re-answer: an answer whose checks fail
     (needs_check / unverified) or that says not_found is sent back once with
     what the check found; the second answer is final.
  C  B, but the sources are the whole pages of the chunks a selector keeps out
     of the top 200 (top 5 always kept, the selector adds at least 3, cap 15).
  D  B plus two more samples of the E3 answer at temperature 0.7; majority vote
     on the answer's key value; no majority = "not_confirmed".

Labels: verified / analysis (all checks passed) are confident; needs_check and
unverified after the re-answer become not_confirmed; not_found stays.
Scores: correct (Groq J2 judge), confidently wrong (verified or analysis and not
correct), not_confirmed and not_found counts, median seconds, tokens, cost.

Decision rule (fixed before the run): the most correct setup wins; setups within
3 questions of the best are tied, and among those the fewest confidently wrong
answers wins. The winner then runs once on test.
"""

from __future__ import annotations

import csv
import gzip
import json
import statistics
import time
from pathlib import Path

import p2_exp1 as e1
from p2_checks import check_answer, parse_number, value_matches

EXP_DIR = Path(__file__).resolve().parent.parent / "results" / "p2_gen" / "exp2"
CONTEXTS = EXP_DIR / "contexts.jsonl.gz"
SELECTIONS = EXP_DIR / "selections.jsonl"
ANSWERS = EXP_DIR / "answers.jsonl"
JUDGEMENTS = EXP_DIR / "judgements.jsonl"
SETUPS = ["A", "B", "C", "D"]


def configure(exp_dir: Path, setups: list[str]) -> None:
    """Point the module at another split's folder (e.g. results/p2_gen/test/exp2) and setups (e.g. ["C"])."""
    global EXP_DIR, CONTEXTS, SELECTIONS, ANSWERS, JUDGEMENTS, SETUPS
    EXP_DIR, SETUPS = exp_dir, list(setups)
    CONTEXTS, SELECTIONS = exp_dir / "contexts.jsonl.gz", exp_dir / "selections.jsonl"
    ANSWERS, JUDGEMENTS = exp_dir / "answers.jsonl", exp_dir / "judgements.jsonl"
PROMPT_VERSION = "E3"
NET, ALWAYS_KEEP, SELECT_MIN, SELECT_CAP = 200, 5, 3, 15
VOTE_TEMPERATURE = 0.7
CONFIDENT = {"verified", "analysis"}

ANSWER_PROMPT = e1.ANSWER_PROMPT.replace(
    '- For not_found, set "answer" to say what is missing,',
    '- Use not_found only when no source holds the figures or statements needed. If they are there, '
    'even in a table or under a different label (e.g. "inventories" for a quick ratio), answer.\n'
    '- For not_found, set "answer" to say what is missing,')
assert ANSWER_PROMPT != e1.ANSWER_PROMPT

REASK_FAILED = """{prompt}

Your previous answer was:
{previous}

A code check of that answer found: {problems}.
Re-read the sources and answer again in the same JSON format:
- copy every quote exactly from the source you cite, and cite the right source id;
- make sure each figure's value appears in its quote;
- in "calculation.inputs" refer to figures as "figures[0]", "figures[1]", ...;
- if the sources do not hold what is needed, answer not_found."""

REASK_NOT_FOUND = """{prompt}

Your previous answer said the sources do not contain what is needed:
{previous}

Look through every source again, including tables and notes, for the figures or statements needed
(they may use different labels). If they are there, answer in the same JSON format with exact quotes.
If they really are not there, answer not_found again."""

SELECT_PROMPT = """You pick the passages needed to answer a question about a company filing.

Question: {question}

Passages:
{passages}

Return JSON only: {{"keep": [passage numbers]}}
- Keep every passage that holds a figure or statement needed for the answer, most useful first.
- For a calculation, keep the passages with each input (for example both current assets and current liabilities).
- Keep at least {least} and at most {most}. When unsure, keep the passage."""


def load() -> list[dict]:
    with gzip.open(CONTEXTS, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def chunk_sources(chunks: list[dict]) -> tuple[dict[str, str], list[str], str]:
    sources = {c["cid"]: c["text"] for c in chunks}
    covered = [f"{c['doc_name']}|{p}" for c in chunks for p in range(c["page_start"], c["page_end"] + 1)]
    block = "\n\n".join(f"[{c['cid']}] {c['doc_name']}, page {c['page_start']}\n{c['text'].strip()}" for c in chunks)
    return sources, covered, block


def page_sources(chunks: list[dict], q: dict) -> tuple[dict[str, str], list[str], str]:
    pages = e1.pages_for(chunks, q)
    sources = {f"P{i}": text for i, (_, _, text) in enumerate(pages, start=1)}
    covered = [f"{doc}|{page}" for doc, page, _ in pages]
    block = "\n\n".join(f"[P{i}] {doc}, page {page}\n{text.strip()}" for i, (doc, page, text) in enumerate(pages, start=1))
    return sources, covered, block


def problems_of(check: dict) -> str:
    lines = [check["reason"]]
    for f in check["figures"]:
        if f.get("quote_status") not in {"exact", "row_match"}:
            lines.append(f'quote "{str(f.get("quote", ""))[:80]}" was {f.get("quote_status")} in source {f.get("source")}')
        elif f.get("number_status") not in {"match", "n/a"}:
            lines.append(f'value {f.get("value")} is not in its quote "{str(f.get("quote", ""))[:80]}"')
    if check.get("calc") and check["calc"] != "recomputed":
        lines.append(f"calculation check: {check['calc']}")
    return "; ".join(lines)


def label(check: dict) -> str:
    return "not_confirmed" if check["tier"] in {"needs_check", "unverified"} else check["tier"]


def key_value(parsed: dict | None):
    """What the vote compares: the calculation result or first figure as a number, else the answer kind."""
    if not isinstance(parsed, dict):
        return ("none",)
    kind = str(parsed.get("answer_kind", "")).lower()
    if kind in {"figure", "calculation"}:
        calc = parsed.get("calculation") or {}
        raw = calc.get("result") if kind == "calculation" else None
        if raw is None:
            figs = parsed.get("figures") or []
            raw = figs[0].get("value") if figs and isinstance(figs[0], dict) else None
        number = parse_number(str(raw)) if raw is not None else None
        if number is not None:
            return ("number", str(raw))
    return ("kind", kind)


def agree(a, b) -> bool:
    if a[0] == "number" and b[0] == "number":
        x, y = parse_number(a[1]), parse_number(b[1])
        return x is not None and y is not None and (value_matches(a[1], [y]) or value_matches(b[1], [x])
                                                    or abs(abs(x) - abs(y)) <= 0.01 * max(abs(x), abs(y)))
    return a == b


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


class Stop(Exception):
    pass


def ask(g, prompt: str, limiter, calls: list, temperature: float = 0.0, max_output: int = 3000) -> str:
    try:
        raw, _ = g.call_gemini(prompt, limiter, max_output=max_output, json_output=True, temperature=temperature)
    except g.DailyQuotaExhausted:
        g.log("Gemini daily quota spent; exp2 continues on the next run")
        raise Stop
    except RuntimeError as error:
        g.log(f"  gemini call failed ({str(error)[:120]}); retry next run")
        raise Stop
    calls.append(dict(g.LAST_CALL))
    return raw


def answer_with_reask(g, q: dict, sources: dict, block: str, limiter, calls: list) -> dict:
    prompt = ANSWER_PROMPT.format(sources=block, question=q["question"])
    raw = ask(g, prompt, limiter, calls)
    parsed = e1.parse_json(raw)
    check = check_answer(parsed, sources)
    attempts = [{"raw": raw[:6000], "tier": check["tier"], "reason": check["reason"]}]
    if check["tier"] in {"needs_check", "unverified", "not_found"}:
        template = REASK_NOT_FOUND if check["tier"] == "not_found" else REASK_FAILED
        raw = ask(g, template.format(prompt=prompt, previous=raw[:4000], problems=problems_of(check)), limiter, calls)
        parsed = e1.parse_json(raw)
        check = check_answer(parsed, sources)
        attempts.append({"raw": raw[:6000], "tier": check["tier"], "reason": check["reason"]})
    return {"parsed": parsed, "check": check, "attempts": attempts, "prompt": prompt}


def record(q, setup, result, sources, covered, calls, extra=None) -> dict:
    parsed, check = result["parsed"], result["check"]
    return {
        "id": q["id"], "setup": setup, "prompt_version": PROMPT_VERSION,
        "answer": str((parsed or {}).get("answer") or result["attempts"][-1]["raw"][-1500:]),
        "kind": (parsed or {}).get("answer_kind"), "parsed": parsed, "tier": check["tier"], "label": label(check),
        "check_reason": check["reason"], "calc": check.get("calc"), "attempts": result["attempts"],
        "reasked": len(result["attempts"]) > 1, "sources": len(sources),
        "evidence_in_context": any(k in covered for k in q["evidence_pages"]), "calls": calls, **(extra or {}),
    }


def run_selection(g, questions: list[dict], deadline: float) -> None:
    done = {r["id"] for r in g.read_jsonl(SELECTIONS)}
    limiter = g.Limiter(**g.LIMITS["gemini"])
    todo = [q for q in questions if q["id"] not in done]
    g.log(f"exp2 selection: {len(done)} done, {len(todo)} to do")
    for q in todo:
        if time.monotonic() > deadline:
            raise Stop
        top = q["top"][:NET]
        passages = "\n\n".join(f"[{i}] {c['doc_name']}, page {c['page_start']}\n{c['text'].strip()}" for i, c in enumerate(top, start=1))
        calls: list = []
        picked = None
        for _ in range(2):
            raw = ask(g, SELECT_PROMPT.format(question=q["question"], passages=passages, least=SELECT_MIN, most=SELECT_CAP - ALWAYS_KEEP),
                      limiter, calls, max_output=600)
            picked = e1.parse_keep(raw, len(top))
            if picked is not None:
                break
        picked = (picked or [])[:SELECT_CAP]
        kept = list(dict.fromkeys(list(range(1, min(ALWAYS_KEEP, len(top)) + 1)) + picked))[:SELECT_CAP]
        g.append_jsonl(SELECTIONS, {"id": q["id"], "picked": picked, "kept": kept, "calls": calls, "at": g.now()})


def run_answers(g, questions: list[dict], deadline: float) -> None:
    done = {(r["id"], r["setup"]) for r in g.read_jsonl(ANSWERS)}
    selections = {r["id"]: r for r in g.read_jsonl(SELECTIONS)}
    limiter = g.Limiter(**g.LIMITS["gemini"])
    b_rows = {r["id"]: r for r in g.read_jsonl(ANSWERS) if r["setup"] == "B"}
    todo = [(s, q) for s in ("B", "C", "D") if s in SETUPS for q in questions if (q["id"], s) not in done]
    g.log(f"exp2 answers: {len(done)} done, {len(todo)} to do ({g.GEN_MODEL})")
    for number, (setup, q) in enumerate(todo, start=1):
        if time.monotonic() > deadline:
            raise Stop
        if setup == "B":
            sources, covered, block = chunk_sources(q["top"][:50])
            calls: list = []
            result = answer_with_reask(g, q, sources, block, limiter, calls)
            row = record(q, "B", result, sources, covered, calls)
            b_rows[q["id"]] = row
        elif setup == "C":
            sel = selections.get(q["id"])
            if sel is None:
                continue
            chosen = [q["top"][i - 1] for i in sel["kept"] if i <= len(q["top"])]
            sources, covered, block = page_sources(chosen, q)
            calls = list(sel["calls"])
            if not sources:
                result = {"parsed": {"answer_kind": "not_found", "answer": "The sources do not contain this information.",
                                     "figures": [], "support": [], "calculation": None},
                          "attempts": [{"raw": "", "tier": "not_found", "reason": "nothing retrieved"}]}
                result["check"] = check_answer(result["parsed"], {})
            else:
                result = answer_with_reask(g, q, sources, block, limiter, calls)
            row = record(q, "C", result, sources, covered, calls, {"kept": sel["kept"]})
        else:  # D: B's answer plus two samples, majority vote
            b = b_rows.get(q["id"])
            if b is None:
                continue
            sources, covered, block = chunk_sources(q["top"][:50])
            calls = list(b["calls"])
            prompt = ANSWER_PROMPT.format(sources=block, question=q["question"])
            samples = []
            for _ in range(2):
                raw = ask(g, prompt, limiter, calls, temperature=VOTE_TEMPERATURE)
                parsed = e1.parse_json(raw)
                samples.append({"raw": raw[:6000], "parsed": parsed, "check": check_answer(parsed, sources)})
            keys = [key_value(b["parsed"])] + [key_value(s["parsed"]) for s in samples]
            if agree(keys[0], keys[1]) or agree(keys[0], keys[2]):
                chosen = {"parsed": b["parsed"], "check": check_answer(b["parsed"], sources), "attempts": b["attempts"]}
                vote = "majority_with_B"
            elif agree(keys[1], keys[2]):
                s = samples[0]
                chosen = {"parsed": s["parsed"], "check": s["check"], "attempts": [{"raw": s["raw"], "tier": s["check"]["tier"], "reason": "vote"}]}
                vote = "majority_against_B"
            else:
                chosen = {"parsed": b["parsed"], "check": check_answer(b["parsed"], sources), "attempts": b["attempts"]}
                vote = "no_majority"
            row = record(q, "D", chosen, sources, covered, calls, {"vote": vote, "keys": [list(k) for k in keys]})
            if vote == "no_majority" and row["label"] != "not_found":
                row["label"] = "not_confirmed"
        g.append_jsonl(ANSWERS, {**row, "at": g.now()})
        if number % 10 == 0 or number == len(todo):
            g.log(f"  exp2 answered {number}/{len(todo)}")


def a_rows(questions: list[dict]) -> list[dict]:
    """Setup A: experiment 1's t50 answers, re-checked with the current checker; no calls."""
    gens = {r["id"]: r for r in _read(e1.GENERATIONS) if r["setup"] == "t50"}
    judged = {r["id"]: r for r in _read(e1.JUDGEMENTS) if r["setup"] == "t50"}
    q1 = {q["id"]: q for q in e1.load()}
    rows = []
    for q in questions:
        gen = gens.get(q["id"])
        if not gen:
            continue
        sources, _, _ = e1.build_sources("t50", q1[q["id"]], None)
        check = check_answer(gen["parsed"], sources)
        rows.append({"id": q["id"], "setup": "A", "answer": gen["answer"], "kind": gen["kind"], "tier": check["tier"],
                     "label": label(check), "check_reason": check["reason"], "reasked": False,
                     "evidence_in_context": gen["evidence_in_context"], "calls": gen["calls"],
                     "verdict": (judged.get(q["id"]) or {}).get("verdict")})
    return rows


def run_judging(g, questions: list[dict], deadline: float) -> None:
    by_id = {q["id"]: q for q in questions}
    done = {(r["id"], r["setup"]) for r in g.read_jsonl(JUDGEMENTS) if r.get("judge_version") == g.JUDGE_VERSION}
    todo = [r for r in g.read_jsonl(ANSWERS) if (r["id"], r["setup"]) not in done]
    limiter = g.Limiter(**g.LIMITS["groq"])
    g.log(f"exp2 judging: {len(done)} done, {len(todo)} to do")
    for row in todo:
        if time.monotonic() > deadline:
            raise Stop
        q = by_id[row["id"]]
        base = {"id": row["id"], "setup": row["setup"], "judge_version": g.JUDGE_VERSION, "at": g.now()}
        if row["kind"] != "not_found" and g.numeric_match(q["gold_answer"], row["answer"]):
            g.append_jsonl(JUDGEMENTS, {**base, "method": "numeric", "verdict": "correct"})
            continue
        prompt = g.JUDGE_PROMPT.format(question=q["question"], gold=q["gold_answer"], answer=row["answer"][-2500:])
        try:
            raw, tokens = g.call_groq(prompt, limiter)
        except g.DailyQuotaExhausted:
            g.log("judge daily quota spent; exp2 judging continues on the next run")
            raise Stop
        except RuntimeError as error:
            g.log(f"judge unavailable ({str(error)[:120]}); continues on the next run")
            raise Stop
        parsed = e1.parse_json(raw) or {}
        verdict = str(parsed.get("verdict", "")).lower().strip()
        if verdict in {"correct", "partial", "incorrect", "refused"}:
            g.append_jsonl(JUDGEMENTS, {**base, "method": "llm", "judge_model": g.JUDGE_MODEL, "verdict": verdict,
                                        "reason": str(parsed.get("reason", ""))[:300], "tokens": tokens})


def _pct(k: int, n: int):
    return round(100 * k / n, 1) if n else None


def summarize(g, questions: list[dict]) -> dict:
    judged = {(r["id"], r["setup"]): r["verdict"] for r in g.read_jsonl(JUDGEMENTS) if r.get("judge_version") == g.JUDGE_VERSION}
    rows = (a_rows(questions) if "A" in SETUPS else []) + list(g.read_jsonl(ANSWERS))
    for r in rows:
        if r["setup"] != "A":
            r["verdict"] = judged.get((r["id"], r["setup"]))
    out: dict = {"updated": g.now(), "generator": g.GEN_MODEL, "judge": g.JUDGE_MODEL, "questions": len(questions),
                 "decision_rule": "most correct wins; within 3 questions of the best = tied; among tied, fewest confidently wrong",
                 "setups": {}}
    for setup in SETUPS:
        items = [r for r in rows if r["setup"] == setup]
        done = [r for r in items if r.get("verdict")]
        ok = [r for r in done if r["verdict"] == "correct"]
        seconds = [e1.SEARCH_SECONDS + sum(c.get("seconds") or 0 for c in r["calls"]) for r in items]
        tin = [sum(c.get("input_tokens") or 0 for c in r["calls"]) for r in items]
        tout = [sum((c.get("output_tokens") or 0) + (c.get("thinking_tokens") or 0) for c in r["calls"]) for r in items]
        labels: dict = {}
        for r in done:
            t = labels.setdefault(r["label"], {"n": 0, "correct": 0})
            t["n"] += 1
            t["correct"] += r["verdict"] == "correct"
        out["setups"][setup] = {
            "answered": len(items), "judged": len(done), "correct": len(ok), "accuracy": _pct(len(ok), len(done)),
            "confidently_wrong": sum(1 for r in done if r["label"] in CONFIDENT and r["verdict"] != "correct"),
            "not_confirmed": sum(1 for r in done if r["label"] == "not_confirmed"),
            "not_found": sum(1 for r in done if r["label"] == "not_found"),
            "reasked": sum(1 for r in items if r.get("reasked")),
            "evidence_in_context": _pct(sum(bool(r["evidence_in_context"]) for r in items), len(items)),
            "seconds_median": round(statistics.median(seconds), 2) if seconds else None,
            "seconds_p95": round(sorted(seconds)[max(0, int(0.95 * len(seconds)) - 1)], 2) if seconds else None,
            "input_tokens_mean": round(statistics.mean(tin)) if tin else None,
            "usd_per_question": round((statistics.mean(tin) * e1.PRICE_IN + statistics.mean(tout) * e1.PRICE_OUT) / 1e6, 5) if tin else None,
            "labels": labels,
            **({"votes": {v: sum(1 for r in items if r.get("vote") == v) for v in ("majority_with_B", "majority_against_B", "no_majority")}}
               if setup == "D" else {}),
        }
    out["complete"] = all(s["judged"] == len(questions) for s in out["setups"].values())
    # The P2-GEN oracle (gold evidence page only) on the same questions, as the ceiling.
    oracle = {r["id"]: r["verdict"] == "correct" for r in g.read_jsonl(EXP_DIR.parent / "judgements.jsonl")
              if r.get("setup") == "oracle" and r.get("judge_version") == g.JUDGE_VERSION}
    ids = [q["id"] for q in questions]
    if all(i in oracle for i in ids):
        out["oracle_correct"] = sum(oracle[i] for i in ids)
        for setup in SETUPS:
            ok = {r["id"] for r in rows if r["setup"] == setup and r.get("verdict") == "correct"}
            out["setups"][setup]["vs_oracle"] = {"setup_only": sum(1 for i in ids if i in ok and not oracle[i]),
                                                 "oracle_only": sum(1 for i in ids if oracle[i] and i not in ok)}
    if out["complete"] and len(SETUPS) > 1:
        best = max(s["correct"] for s in out["setups"].values())
        tied = {k: s for k, s in out["setups"].items() if s["correct"] >= best - 3}
        out["winner"] = min(tied, key=lambda k: (tied[k]["confidently_wrong"], -tied[k]["correct"]))
    (EXP_DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (EXP_DIR / "per_question.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["id", "setup", "verdict", "label", "tier", "kind", "reasked", "evidence_in_context", "check_reason", "answer"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["id"], r["setup"])):
            writer.writerow({**r, "answer": str(r.get("answer", ""))[:300]})
    return out


def run(g, deadline: float, summary_only: bool = False) -> bool:
    questions = load()
    g.log(f"== {EXP_DIR.relative_to(EXP_DIR.parents[2])} setups {SETUPS}")
    if not summary_only:
        try:
            if "C" in SETUPS:
                run_selection(g, questions, deadline)
            run_answers(g, questions, deadline)
            run_judging(g, questions, deadline)
        except Stop:
            pass
    out = summarize(g, questions)
    for setup, s in out["setups"].items():
        g.log(f"exp2 {setup} answered {s['answered']:3d} judged {s['judged']:3d} correct {s['correct']} "
              f"confidently_wrong {s['confidently_wrong']} not_confirmed {s['not_confirmed']} median {s['seconds_median']}s")
    if out.get("winner"):
        g.log(f"exp2 winner: {out['winner']}")
    return out["complete"]
