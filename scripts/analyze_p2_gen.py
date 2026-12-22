"""Analyse P2-GEN results and build a blind review sheet for a human grader.

Reads results/p2_gen/{contexts.jsonl.gz, generations.jsonl, judgements.jsonl}.

  python scripts/analyze_p2_gen.py                 # tables + analysis.json
  python scripts/analyze_p2_gen.py --review-sheet  # also review_sheet.csv + review_key.csv

Analysis questions:
  1. Accuracy per setup, with Wilson 95% intervals (n=75, so they are wide).
  2. Paired comparisons on the same questions (exact McNemar test).
  3. Accuracy split by whether the evidence was in the context: does more
     context help because it catches the evidence, or does it also hurt
     (distraction) when the evidence was already there?
  4. Gap closed: how much of the no_context -> oracle gap a setup recovers.

The review sheet is blind: it shows question, reference and answer, never the
setup or the judge's verdict. review_key.csv maps each row back.

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETUPS = ["oracle", "large_top20", "large_top10", "semantic_top20", "no_context"]
PAIRS = [("large_top20", "large_top10"), ("large_top20", "semantic_top20"),
         ("oracle", "large_top20"), ("large_top20", "no_context")]
PROMPT_VERSION = "V3"
JUDGE_VERSION = "J2"  # --judge-version J1 for the first, stricter judge


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value on the discordant pairs b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(results: Path, judge_version: str = JUDGE_VERSION) -> tuple[list[dict], dict, dict]:
    with gzip.open(results / "contexts.jsonl.gz", "rt", encoding="utf-8") as file:
        questions = [json.loads(line) for line in file]
    gens = {(r["id"], r["setup"]): r for r in read_jsonl(results / "generations.jsonl")
            if r.get("prompt_version") == PROMPT_VERSION}
    judged = {(r["id"], r["setup"]): r for r in read_jsonl(results / "judgements.jsonl")
              if r.get("judge_version") == judge_version}
    return questions, gens, judged


def evidence_hit(question: dict, setup: str) -> bool:
    return any(chunk.get("relevant") for chunk in question["contexts"].get(setup, []))


def analyse(questions: list[dict], judged: dict) -> dict:
    ids = [q["id"] for q in questions]
    correct = {key: row["verdict"] == "correct" for key, row in judged.items()}
    out: dict = {"questions": len(questions), "setups": {}, "pairs": [], "by_evidence": {}, "by_type": {}}

    for setup in SETUPS:
        keys = [(i, setup) for i in ids if (i, setup) in judged]
        n, k = len(keys), sum(correct[key] for key in keys)
        verdicts = Counter(judged[key]["verdict"] for key in keys)
        lo, hi = wilson(k, n)
        out["setups"][setup] = {"judged": n, "correct": k, "acc": k / n if n else None, "ci95": [lo, hi],
                                "correct_or_partial": (k + verdicts["partial"]) / n if n else None,
                                "verdicts": dict(verdicts),
                                "llm_judged": sum(1 for key in keys if judged[key].get("method") == "llm")}

    acc = {s: v["acc"] for s, v in out["setups"].items()}
    if None not in (acc.get("oracle"), acc.get("no_context")) and acc["oracle"] != acc["no_context"]:
        span = acc["oracle"] - acc["no_context"]
        out["gap_closed"] = {s: (acc[s] - acc["no_context"]) / span for s in SETUPS if acc[s] is not None}

    for a, b in PAIRS:
        shared = [i for i in ids if (i, a) in judged and (i, b) in judged]
        only_a = sum(1 for i in shared if correct[(i, a)] and not correct[(i, b)])
        only_b = sum(1 for i in shared if correct[(i, b)] and not correct[(i, a)])
        out["pairs"].append({"a": a, "b": b, "n": len(shared), "a_only": only_a, "b_only": only_b,
                             "p_exact": mcnemar_exact(only_a, only_b)})

    by_q = {q["id"]: q for q in questions}
    for setup in SETUPS:
        if setup == "no_context":
            continue
        split: dict = {}
        for label, want in (("evidence_in", True), ("evidence_out", False)):
            keys = [(i, setup) for i in ids if (i, setup) in judged and evidence_hit(by_q[i], setup) == want]
            k = sum(correct[key] for key in keys)
            split[label] = {"n": len(keys), "correct": k, "acc": k / len(keys) if keys else None}
        out["by_evidence"][setup] = split

    types = sorted({q["question_type"] for q in questions})
    for setup in SETUPS:
        row = {}
        for t in types:
            keys = [(q["id"], setup) for q in questions if q["question_type"] == t and (q["id"], setup) in judged]
            row[t] = {"n": len(keys), "acc": sum(correct[k] for k in keys) / len(keys) if keys else None}
        out["by_type"][setup] = row

    # Questions oracle gets right but large_top20 gets wrong, with whether the
    # evidence was in large_top20's context: the list to read by hand.
    out["oracle_only"] = [
        {"id": i, "evidence_in_large_top20": evidence_hit(by_q[i], "large_top20")}
        for i in ids if correct.get((i, "oracle")) and (i, "large_top20") in judged and not correct[(i, "large_top20")]
    ]
    return out


def pct(x: float | None) -> str:
    return "  -  " if x is None or x != x else f"{100 * x:5.1f}"


def print_report(a: dict) -> None:
    print(f"\nAccuracy (judge verdict 'correct'), n={a['questions']} questions")
    print(f"{'setup':15s} {'judged':>6s} {'acc':>6s} {'95% CI':>15s} {'c+p':>6s} {'gap':>6s}  verdicts")
    for s, v in a["setups"].items():
        gap = a.get("gap_closed", {}).get(s)
        print(f"{s:15s} {v['judged']:6d} {pct(v['acc'])} [{pct(v['ci95'][0])},{pct(v['ci95'][1])}] "
              f"{pct(v['correct_or_partial'])} {pct(gap)}  {v['verdicts']}")
    print("\nPaired (same questions): A-only / B-only correct, exact McNemar p")
    for p in a["pairs"]:
        print(f"  {p['a']:15s} vs {p['b']:15s} n={p['n']:3d}  {p['a_only']:2d} / {p['b_only']:2d}  p={p['p_exact']:.3f}")
    print("\nAccuracy by whether the evidence page was in the context")
    for s, v in a["by_evidence"].items():
        i, o = v["evidence_in"], v["evidence_out"]
        print(f"  {s:15s} in: {pct(i['acc'])} ({i['correct']}/{i['n']})   out: {pct(o['acc'])} ({o['correct']}/{o['n']})")
    print("\nAccuracy by question type")
    types = sorted(next(iter(a["by_type"].values())).keys())
    print("  " + f"{'setup':15s}" + "".join(f"{t[:16]:>18s}" for t in types))
    for s, row in a["by_type"].items():
        print("  " + f"{s:15s}" + "".join(f"{pct(row[t]['acc']):>12s} (n={row[t]['n']:2d})" for t in types))
    print(f"\nOracle right, large_top20 wrong: {len(a['oracle_only'])} questions "
          f"({sum(r['evidence_in_large_top20'] for r in a['oracle_only'])} had the evidence in context)")


def review_sheet(questions: list[dict], gens: dict, judged: dict, results: Path, size: int, seed: int) -> None:
    """Stratified blind sample: every judge-graded verdict class, no_context left out."""
    pool = defaultdict(list)
    for key, row in judged.items():
        if key[1] == "no_context" or key not in gens:
            continue
        pool[(row.get("method"), row["verdict"])].append(key)
    rng = random.Random(seed)
    strata = sorted(pool)
    picked: list = []
    # Round-robin over strata so rare verdicts (partial, refused, numeric) are all represented.
    for group in strata:
        rng.shuffle(pool[group])
    while len(picked) < size and any(pool.values()):
        for group in strata:
            if pool[group] and len(picked) < size:
                picked.append(pool[group].pop())
    rng.shuffle(picked)

    by_q = {q["id"]: q for q in questions}
    with (results / "review_sheet.csv").open("w", newline="", encoding="utf-8") as sheet, \
         (results / "review_key.csv").open("w", newline="", encoding="utf-8") as key_file:
        s, k = csv.writer(sheet), csv.writer(key_file)
        s.writerow(["row", "question", "reference_answer", "candidate_final_answer", "candidate_full_answer",
                    "your_verdict (correct/partial/incorrect/refused)", "notes"])
        k.writerow(["row", "id", "setup", "judge_method", "judge_verdict", "judge_reason"])
        for n, (qid, setup) in enumerate(picked, start=1):
            q, g, j = by_q[qid], gens[(qid, setup)], judged[(qid, setup)]
            s.writerow([n, q["question"], q["gold_answer"], g["final_answer"], g["answer"], "", ""])
            k.writerow([n, qid, setup, j.get("method"), j["verdict"], j.get("reason", "")])
    print(f"\nreview sheet: {len(picked)} rows -> {results / 'review_sheet.csv'} (key: review_key.csv)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "p2_gen")
    parser.add_argument("--review-sheet", action="store_true")
    parser.add_argument("--sheet-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--judge-version", default=JUDGE_VERSION)
    args = parser.parse_args()

    questions, gens, judged = load(args.results, args.judge_version)
    if not judged:
        raise SystemExit(f"no {args.judge_version} judgements in {args.results} yet")
    analysis = analyse(questions, judged)
    print_report(analysis)
    (args.results / f"analysis_{args.judge_version}.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    if args.review_sheet:
        review_sheet(questions, gens, judged, args.results, args.sheet_size, args.seed)


if __name__ == "__main__":
    main()
