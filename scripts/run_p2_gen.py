"""P2-GEN: generate answers and judge them, within free-tier limits. Resumable.

Reads results/p2_gen/contexts.jsonl.gz (from build_p2_contexts.py), then:
  1. generation: Gemini Flash-Lite answers each question once per setup
  2. correctness: code accepts numeric answers that match the gold number;
     everything else goes to an LLM judge on Groq (gpt-oss-120b)
  3. writes summary.json and per_question.csv

Every call is appended to a jsonl file the moment it returns, so the script
can stop at any time and pick up where it left off. When a provider's daily
quota is spent it stops calling that provider and exits cleanly; the next
run (e.g. tomorrow's scheduled workflow) continues.

Standard library only, so it runs anywhere with Python 3.10+.

  GEMINI_API_KEY=... GROQ_API_KEY=... python scripts/run_p2_gen.py
  python scripts/run_p2_gen.py --summary-only
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Each results dir holds its own contexts and results: dev first, then the
# held-out test split (built from the FINAL retrieval run). Dirs without a
# contexts file are skipped. Test lives under p2_gen/ so the workflow's
# "git add results/p2_gen" commits it too.
RESULTS_DIRS = [ROOT / "results" / "p2_gen", ROOT / "results" / "p2_gen" / "test"]


def use_dir(path: Path) -> None:
    global OUT_DIR, CONTEXTS, GENERATIONS, JUDGEMENTS
    OUT_DIR = path
    CONTEXTS = path / "contexts.jsonl.gz"
    GENERATIONS = path / "generations.jsonl"
    JUDGEMENTS = path / "judgements.jsonl"


use_dir(RESULTS_DIRS[0])

# Run order: the most informative setups first, so partial results are useful.
SETUPS = ["large_top20", "oracle", "no_context", "semantic_top20", "large_top10"]
PROMPT_VERSION = "V3"
# Judge: "groq" (default) or "gemini" (Gemini Flash's free tier allowed only
# ~20 judgements a day on 2026-12-09). Each judge writes its own judge_version, so
# summaries never mix verdicts from two judges.
JUDGE_PROVIDER = os.environ.get("P2_JUDGE_PROVIDER", "groq")
JUDGE_VERSION = {"groq": "J2", "gemini": "J2G"}[JUDGE_PROVIDER]  # J1: no rounding slack, extra detail graded partial

# Set P2_GEN_MODEL to pin a model; otherwise the newest Flash-Lite model the
# key can use is looked up at start (Google retires model names over time).
GEN_MODEL = os.environ.get("P2_GEN_MODEL", "gemini-3.5-flash-lite")  # pinned: every result so far uses it; "" = auto-pick newest
# With the Gemini judge, P2_JUDGE_MODEL pins it; otherwise the newest Flash
# (not Flash-Lite) model is picked, so the judge is not the generator itself.
# gemini-3.5-flash is pinned for the Gemini judge (the 3.6-3.8 Flash models
# returned 503s on the free tier); P2_JUDGE_MODEL=auto probes newest-first instead.
JUDGE_MODEL = os.environ.get("P2_JUDGE_MODEL", "openai/gpt-oss-120b" if JUDGE_PROVIDER == "groq" else "gemini-3.5-flash")

# Free-tier limits, kept a little under the published numbers.
LIMITS = {
    "gemini": {"rpm": int(os.environ.get("GEMINI_RPM", 9)), "tpm": 240_000},
    "gemini_judge": {"rpm": int(os.environ.get("GEMINI_JUDGE_RPM", 9)), "tpm": 240_000},
    "groq": {"rpm": int(os.environ.get("GROQ_RPM", 25)), "tpm": int(os.environ.get("GROQ_TPM", 7_500))},
}

GEN_PROMPT = """You are a financial analyst answering a question about a company's filings (10-K, 10-Q, 8-K or earnings release).

Rules:
- Take every figure from the excerpts below. Do not make up numbers.
- You may use general financial knowledge to interpret them, for example which metrics make sense for a bank.
- If you calculate something, show the calculation in one or two lines.
- If the excerpts do not contain what is needed, say so plainly.
- End with exactly one line in the form: Final answer: <your answer>

{context}

Question: {question}"""

NO_CONTEXT = "No excerpts are provided. Answer from your own knowledge, and say so if you do not know."

JUDGE_PROMPT = """You grade answers to questions about company financial filings against a reference answer written by a financial analyst.

Question: {question}

Reference answer: {gold}

Candidate answer (its final line is its conclusion):
{answer}

Grade the candidate's conclusion:
- "correct": same conclusion as the reference. Numbers may differ by rounding (within about 1%) or by equivalent units (e.g. 1,577 million = 1.577 billion). Extra details beyond the reference do not lower the grade unless they contradict it.
- "partial": part of the reference's conclusion is right and part is missing or wrong.
- "incorrect": a different number, period, entity or conclusion.
- "refused": the candidate says it cannot answer or lacks the information.

Reply with JSON only: {{"verdict": "correct|partial|incorrect|refused", "reason": "<one short sentence>"}}"""


# Groq sits behind Cloudflare, which rejects the default "Python-urllib" agent
# with "error code: 1010".
USER_AGENT = "ragproject-p2-gen/1.0"


class DailyQuotaExhausted(Exception):
    pass


# The last successful Gemini call: pure call time (request to response, no
# rate-limit waits or retries) and the API's token counts.
LAST_CALL: dict = {}


# ------------------------------------------------------------------ io helpers


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {message}", flush=True)


# ------------------------------------------------------------------ rate limit


class Limiter:
    """Sliding one-minute window on requests and tokens."""

    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm, self.tpm = rpm, tpm
        self.calls: deque[tuple[float, int]] = deque()

    def wait(self, tokens: int) -> None:
        while True:
            cutoff = time.monotonic() - 60
            while self.calls and self.calls[0][0] < cutoff:
                self.calls.popleft()
            used = sum(t for _, t in self.calls)
            if len(self.calls) < self.rpm and used + tokens <= self.tpm:
                return
            time.sleep(1 if not self.calls else max(1.0, self.calls[0][0] + 60.5 - time.monotonic()))

    def record(self, tokens: int) -> None:
        self.calls.append((time.monotonic(), tokens))


def estimate_tokens(text: str, output: int) -> int:
    return len(text) // 4 + output


# ------------------------------------------------------------------ providers


def post(url: str, body: dict, headers: dict, timeout: int = 180) -> tuple[int, dict, dict]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}"), dict(response.headers)
    except urllib.error.HTTPError as error:
        raw = error.read() or b"{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw.decode(errors="replace")[:500]}
        return error.code, payload, dict(error.headers or {})
    except (TimeoutError, urllib.error.URLError, ConnectionError) as error:
        # A dropped or timed-out connection is retried like a 503.
        return 599, {"error": f"network: {error}"}, {}


def gemini_models(family: str) -> list[str]:
    """Text models of a family ("flash-lite" or "flash") that support generateContent for this key, newest stable first."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set")
    names: list[str] = []
    page = ""
    for _ in range(10):
        url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200" + (f"&pageToken={page}" if page else "")
        request = urllib.request.Request(url, headers={"x-goog-api-key": key, "User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
        for model in data.get("models", []):
            name = model.get("name", "").removeprefix("models/")
            in_family = ("flash-lite" in name) if family == "flash-lite" else ("flash" in name and "lite" not in name)
            if ("generateContent" in model.get("supportedGenerationMethods", []) and in_family
                    and not re.search(r"tts|image|audio|live|native|embed|vision|thinking|computer|omni", name)):
                names.append(name)
        page = data.get("nextPageToken", "")
        if not page:
            break
    if not names:
        raise SystemExit(f"no {family} model available to this key; set P2_GEN_MODEL / P2_JUDGE_MODEL")

    def rank(name: str) -> tuple:
        version = [int(part) for part in re.findall(r"\d+", name.split("flash")[0])]
        unstable = any(word in name for word in ("preview", "exp", "latest"))
        return (not unstable, version, -len(name))

    ranked = sorted(names, key=rank, reverse=True)
    log(f"{family} models for this key, best first: {', '.join(ranked)}")
    return ranked


def resolve_gemini_model(family: str = "flash-lite") -> str:
    """Newest stable text model of a family that supports generateContent for this key."""
    best = gemini_models(family)[0]
    log(f"using {best}")
    return best


def pick_gemini_judge() -> str:
    """Newest Flash model that answers a tiny request now. The newest models
    can return 503 for hours on the free tier, so each is probed in turn."""
    key = os.environ.get("GEMINI_API_KEY")
    names = gemini_models("flash")
    for name in names:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
        body = {"contents": [{"parts": [{"text": 'Reply with {"ok": true}'}]}],
                "generationConfig": {"maxOutputTokens": 200, "responseMimeType": "application/json"}}
        status, data, _ = post(url, body, {"x-goog-api-key": key}, timeout=60)
        log(f"  judge probe {name}: {status}")
        if status == 200:
            return name
    raise SystemExit("no Gemini Flash model answered; set P2_JUDGE_MODEL or P2_JUDGE_PROVIDER=groq")


# GEMINI_API_KEY, then GEMINI_API_KEY_2, _3, ...: when one key's daily quota is spent,
# generation moves on to the next (a key from another Google Cloud project has its own quota).
GEMINI_KEYS = [k for k in [os.environ.get("GEMINI_API_KEY")] + [os.environ.get(f"GEMINI_API_KEY_{i}") for i in range(2, 10)] if k]


def call_gemini(prompt: str, limiter: Limiter, model: str = "", max_output: int = 1500, json_output: bool = False,
                temperature: float = 0.0) -> tuple[str, int]:
    if not GEMINI_KEYS:
        raise SystemExit("GEMINI_API_KEY is not set")
    while True:
        try:
            return call_gemini_with_key(prompt, limiter, GEMINI_KEYS[0], model, max_output, json_output, temperature)
        except DailyQuotaExhausted:
            GEMINI_KEYS.pop(0)
            if not GEMINI_KEYS:
                raise
            log(f"gemini key spent for today; {len(GEMINI_KEYS)} key(s) left")


def call_gemini_with_key(prompt: str, limiter: Limiter, key: str, model: str, max_output: int, json_output: bool,
                         temperature: float) -> tuple[str, int]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model or GEN_MODEL}:generateContent"
    config: dict = {"temperature": temperature, "maxOutputTokens": max_output}
    if json_output:
        config["responseMimeType"] = "application/json"
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config}
    for attempt in range(6):
        limiter.wait(estimate_tokens(prompt, max_output))
        started = time.monotonic()
        status, data, _ = post(url, body, {"x-goog-api-key": key})
        if status == 200:
            meta = data.get("usageMetadata", {})
            LAST_CALL.clear()
            LAST_CALL.update({"seconds": round(time.monotonic() - started, 3),
                              "input_tokens": meta.get("promptTokenCount"),
                              "output_tokens": meta.get("candidatesTokenCount"),
                              "thinking_tokens": meta.get("thoughtsTokenCount", 0)})
            usage = meta.get("totalTokenCount", estimate_tokens(prompt, 300))
            limiter.record(usage)
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            return "".join(part.get("text", "") for part in parts).strip(), usage
        limiter.record(estimate_tokens(prompt, 0))
        text = json.dumps(data)
        if status == 429 and "PerDay" in text:
            raise DailyQuotaExhausted("gemini daily quota")
        if status in (429, 500, 502, 503, 504, 599):
            delay = 30 * (attempt + 1)
            match = re.search(r'"retryDelay":\s*"(\d+)s"', text)
            if match:
                delay = int(match.group(1)) + 2
            log(f"gemini {status}, retrying in {delay}s")
            time.sleep(delay)
            continue
        raise RuntimeError(f"gemini {status}: {text[:1500]}")
    raise RuntimeError("gemini: too many retries")


# GROQ_API_KEY, then GROQ_API_KEY_2, GROQ_API_KEY_3, ...: when one key's daily
# limit is spent, judging moves on to the next. Groq's limits are per
# organization, so extra keys only help if they come from another organization.
GROQ_KEYS = [k for k in [os.environ.get("GROQ_API_KEY")] + [os.environ.get(f"GROQ_API_KEY_{i}") for i in range(2, 10)] if k]


def call_groq(prompt: str, limiter: Limiter) -> tuple[str, int]:
    while GROQ_KEYS:
        try:
            return call_groq_with_key(prompt, limiter, GROQ_KEYS[0])
        except DailyQuotaExhausted:
            GROQ_KEYS.pop(0)
            if GROQ_KEYS:
                log(f"groq key spent for today; {len(GROQ_KEYS)} key(s) left")
    raise DailyQuotaExhausted("groq daily quota (every key)")


def call_groq_with_key(prompt: str, limiter: Limiter, key: str) -> tuple[str, int]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    body = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_completion_tokens": 600,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    for attempt in range(6):
        limiter.wait(estimate_tokens(prompt, 600))
        status, data, headers = post(url, body, {"Authorization": f"Bearer {key}"})
        if status == 200:
            usage = data.get("usage", {}).get("total_tokens", estimate_tokens(prompt, 300))
            limiter.record(usage)
            return data["choices"][0]["message"].get("content", "").strip(), usage
        limiter.record(estimate_tokens(prompt, 0))
        text = json.dumps(data).lower()
        if status == 429 and ("per day" in text or "(tpd)" in text or "(rpd)" in text):
            raise DailyQuotaExhausted("groq daily quota")
        if status in (429, 500, 502, 503, 504, 599):
            delay = 20 * (attempt + 1)
            retry_after = {k.lower(): v for k, v in headers.items()}.get("retry-after")
            if retry_after:
                try:
                    delay = int(float(retry_after)) + 2
                except ValueError:
                    pass
            log(f"groq {status}, retrying in {delay}s")
            time.sleep(delay)
            continue
        raise RuntimeError(f"groq {status}: {text[:1500]}")
    raise RuntimeError("groq: too many retries")


# ------------------------------------------------------------------ prompts


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return NO_CONTEXT
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        pages = chunk["page_start"] if chunk["page_start"] == chunk["page_end"] else f"{chunk['page_start']}-{chunk['page_end']}"
        blocks.append(f"[{index}] {chunk['doc_name']}, page {pages}\n{chunk['text'].strip()}")
    return "Excerpts:\n\n" + "\n\n".join(blocks)


def final_answer(answer: str) -> str:
    matches = re.findall(r"final answer\s*[:：]\s*(.+)", answer, flags=re.IGNORECASE)
    return matches[-1].strip() if matches else answer.strip().splitlines()[-1].strip() if answer.strip() else ""


# ------------------------------------------------------------------ numeric check

NUMBER = re.compile(r"-?\(?\$?\s?\d[\d,]*(?:\.\d+)?\)?%?")


def parse_number(text: str) -> float | None:
    cleaned = text.replace("$", "").replace(",", "").replace("%", "").replace("(", "-").replace(")", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def gold_number(gold: str) -> float | None:
    """The gold answer if it is a single number like '$1577.00', '55.1%' or '42.69'."""
    text = gold.strip().rstrip(".")
    if not re.fullmatch(r"-?\$?\s?-?[\d,]*\.?\d+\s?%?", text):
        return None
    return parse_number(text)


def numeric_match(gold: str, final: str) -> bool:
    """True only when a number in the final answer matches the gold number.

    A match is accepted at once; anything else goes to the LLM judge, so a
    unit or wording difference is never marked wrong by code.
    """
    target = gold_number(gold)
    if target is None:
        return False
    decimals = len(gold.split(".")[1].rstrip("%").strip()) if "." in gold else 0
    for token in NUMBER.findall(final):
        value = parse_number(token)
        if value is None:
            continue
        if abs(value - target) <= max(0.5 * 10 ** -max(decimals, 0), abs(target) * 0.01):
            return True
    return False


# ------------------------------------------------------------------ steps


def load_contexts() -> list[dict]:
    if not CONTEXTS.exists():
        raise SystemExit(f"missing {CONTEXTS.relative_to(ROOT)}: run scripts/build_p2_contexts.py first")
    with gzip.open(CONTEXTS, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def run_generation(questions: list[dict], deadline: float, limit: int | None) -> bool:
    done = {(row["id"], row["setup"]) for row in read_jsonl(GENERATIONS) if row.get("prompt_version") == PROMPT_VERSION}
    limiter = Limiter(**LIMITS["gemini"])
    todo = [(setup, q) for setup in SETUPS for q in questions if (q["id"], setup) not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f"generation: {len(done)} done, {len(todo)} to do ({GEN_MODEL})")
    for number, (setup, q) in enumerate(todo, start=1):
        if time.monotonic() > deadline:
            log("time budget reached; stopping generation")
            return False
        prompt = GEN_PROMPT.format(context=format_context(q["contexts"][setup]), question=q["question"])
        try:
            answer, tokens = call_gemini(prompt, limiter)
        except DailyQuotaExhausted:
            log("Gemini daily quota spent; generation continues on the next run")
            return False
        append_jsonl(GENERATIONS, {
            "id": q["id"], "setup": setup, "model": GEN_MODEL, "prompt_version": PROMPT_VERSION,
            "answer": answer, "final_answer": final_answer(answer), "tokens": tokens, "at": now(),
        })
        if number % 10 == 0 or number == len(todo):
            log(f"  generated {number}/{len(todo)}")
    return True


def run_judging(questions: list[dict], deadline: float, limit: int | None) -> bool:
    by_id = {q["id"]: q for q in questions}
    generations = [row for row in read_jsonl(GENERATIONS) if row.get("prompt_version") == PROMPT_VERSION]
    done = {(row["id"], row["setup"]) for row in read_jsonl(JUDGEMENTS) if row.get("judge_version") == JUDGE_VERSION}
    todo = [row for row in generations if (row["id"], row["setup"]) not in done]
    if limit is not None:
        todo = todo[:limit]
    limiter = Limiter(**LIMITS["groq" if JUDGE_PROVIDER == "groq" else "gemini_judge"])
    log(f"judging: {len(done)} done, {len(todo)} to do ({JUDGE_MODEL})")
    for number, gen in enumerate(todo, start=1):
        if time.monotonic() > deadline:
            log("time budget reached; stopping judging")
            return False
        q = by_id[gen["id"]]
        base = {"id": gen["id"], "setup": gen["setup"], "judge_version": JUDGE_VERSION, "at": now()}
        if numeric_match(q["gold_answer"], gen["final_answer"]):
            append_jsonl(JUDGEMENTS, {**base, "method": "numeric", "verdict": "correct", "reason": "number matches the reference"})
            continue
        prompt = JUDGE_PROMPT.format(question=q["question"], gold=q["gold_answer"], answer=gen["answer"][-2500:])
        try:
            if JUDGE_PROVIDER == "groq":
                raw, tokens = call_groq(prompt, limiter)
            else:
                raw, tokens = call_gemini(prompt, limiter, model=JUDGE_MODEL, max_output=4000, json_output=True)
        except DailyQuotaExhausted:
            log(f"{JUDGE_PROVIDER} judge daily quota spent; judging continues on the next run")
            return False
        except RuntimeError as error:
            log(f"judge unavailable ({str(error)[:200]}); judging continues on the next run")
            return False
        try:
            parsed = json.loads(raw)
            verdict = str(parsed.get("verdict", "")).lower().strip()
            reason = str(parsed.get("reason", ""))[:300]
        except json.JSONDecodeError:
            verdict, reason = "", raw[:300]
        if verdict not in {"correct", "partial", "incorrect", "refused"}:
            log(f"  unparseable verdict for {gen['id']}/{gen['setup']}; will retry next run")
            continue
        append_jsonl(JUDGEMENTS, {**base, "method": "llm", "judge_model": JUDGE_MODEL, "verdict": verdict, "reason": reason, "tokens": tokens})
        if number % 10 == 0 or number == len(todo):
            log(f"  judged {number}/{len(todo)}")
    return True


def summarize(questions: list[dict]) -> dict:
    by_id = {q["id"]: q for q in questions}
    gens = {(r["id"], r["setup"]): r for r in read_jsonl(GENERATIONS) if r.get("prompt_version") == PROMPT_VERSION}
    judged = {(r["id"], r["setup"]): r for r in read_jsonl(JUDGEMENTS) if r.get("judge_version") == JUDGE_VERSION}

    summary: dict = {"updated": now(), "generator": GEN_MODEL or "see generations.jsonl", "judge": JUDGE_MODEL,
                     "prompt_version": PROMPT_VERSION, "judge_version": JUDGE_VERSION,
                     "questions": len(questions), "setups": {}}
    for setup in SETUPS:
        rows = [judged[(q["id"], setup)] for q in questions if (q["id"], setup) in judged]
        verdicts = Counter(row["verdict"] for row in rows)
        per_type = defaultdict(Counter)
        for row in rows:
            per_type[by_id[row["id"]]["question_type"]][row["verdict"]] += 1
        n = len(rows)
        summary["setups"][setup] = {
            "generated": sum(1 for q in questions if (q["id"], setup) in gens),
            "judged": n,
            "correct": round(verdicts["correct"] / n, 4) if n else None,
            "correct_or_partial": round((verdicts["correct"] + verdicts["partial"]) / n, 4) if n else None,
            "verdicts": dict(verdicts),
            "correct_by_type": {t: round(c["correct"] / sum(c.values()), 4) for t, c in sorted(per_type.items())},
            "numeric_checks": sum(1 for row in rows if row["method"] == "numeric"),
        }
    complete = all(s["judged"] == len(questions) for s in summary["setups"].values())
    summary["complete"] = complete
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with (OUT_DIR / "per_question.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "question_type", "setup", "question", "gold_answer", "final_answer", "verdict", "method", "judge_reason", "full_answer"])
        for q in questions:
            for setup in SETUPS:
                gen = gens.get((q["id"], setup))
                if not gen:
                    continue
                verdict = judged.get((q["id"], setup), {})
                writer.writerow([q["id"], q["question_type"], setup, q["question"], q["gold_answer"], gen["final_answer"],
                                 verdict.get("verdict", ""), verdict.get("method", ""), verdict.get("reason", ""), gen["answer"]])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-minutes", type=float, default=320, help="stop cleanly after this long")
    parser.add_argument("--limit", type=int, help="at most this many new calls per stage (for a smoke test)")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    global GEN_MODEL, JUDGE_MODEL
    # Newest split first, so a judge's daily quota goes to the test split before dev.
    dirs = [d for d in reversed(RESULTS_DIRS) if (d / "contexts.jsonl.gz").exists()]
    if not dirs:
        raise SystemExit("no contexts.jsonl.gz found: run scripts/build_p2_contexts.py first")
    if not args.summary_only and not GEN_MODEL:
        GEN_MODEL = resolve_gemini_model()
    if not args.summary_only and JUDGE_PROVIDER == "gemini" and JUDGE_MODEL in ("", "auto"):
        JUDGE_MODEL = pick_gemini_judge()
    deadline = time.monotonic() + args.max_minutes * 60
    all_complete = True
    for directory in dirs:
        use_dir(directory)
        log(f"== {directory.relative_to(ROOT)}")
        questions = load_contexts()
        if not args.summary_only:
            run_generation(questions, deadline, args.limit)
            run_judging(questions, deadline, args.limit)
        summary = summarize(questions)
        for setup, stats in summary["setups"].items():
            log(f"{setup:15s} generated {stats['generated']:3d}  judged {stats['judged']:3d}  correct {stats['correct']}")
        all_complete = all_complete and summary["complete"]
    exp1 = ROOT / "results" / "p2_gen" / "exp1" / "contexts.jsonl.gz"
    if exp1.exists():
        import p2_exp1  # experiment 1: baskets, cited answers, checks (see p2_exp1.py)
        all_complete = p2_exp1.run(sys.modules[__name__], deadline, summary_only=args.summary_only) and all_complete
    exp2 = ROOT / "results" / "p2_gen" / "exp2" / "contexts.jsonl.gz"
    if exp2.exists():
        import p2_exp2  # experiment 2: re-answer, wider selector, vote (see p2_exp2.py)
        all_complete = p2_exp2.run(sys.modules[__name__], deadline, summary_only=args.summary_only) and all_complete
    exp2_test = ROOT / "results" / "p2_gen" / "test" / "exp2" / "contexts.jsonl.gz"
    if exp2_test.exists():
        import p2_exp2  # final test run: only the dev winner, setup C
        p2_exp2.configure(exp2_test.parent, ["C"])
        all_complete = p2_exp2.run(sys.modules[__name__], deadline, summary_only=args.summary_only) and all_complete
    log("ALL DONE: every setup generated and judged" if all_complete else "not finished yet; the next run continues")
    return 0


if __name__ == "__main__":
    sys.exit(main())
