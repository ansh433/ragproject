# Filing Q&A: retrieval-augmented answers over SEC filings

Ask a question about a company's SEC filing and get an answer in which every figure is quoted from a page of the filing, the quote and the number are checked by code, any arithmetic is recomputed, and each citation opens the PDF at that page. Answers the checks cannot confirm are labelled as such instead of being presented as fact.

Generator: Gemini 3.5 Flash-Lite (free tier). Embeddings: bge-large-en-v1.5. Evaluated on FinanceBench.

## Results

| FinanceBench, judged correct | Dev (75 q) | Test (75 q) |
|---|---|---|
| This pipeline (setup C) | 61 / 75 (81.3%) | **51 / 75 (68.0%)** |
| Oracle: the model given the gold evidence pages | 64 / 75 (85.3%) | 63 / 75 (84.0%) |
| Simple RAG baseline (top-20 chunks, no checks) | 47 / 75 (62.7%) | 51 / 75 (68.0%) |

- The test number is the one to quote. Dev was used to choose between setups, and its 81.3% did not hold: on test the pipeline matches the simple baseline (4 questions each way) and is 16 points below the oracle (2 vs 14 discordant questions, paired McNemar p = 0.004).
- What the pipeline adds over the baseline is not accuracy but checked answers: every figure carries a page citation, and the label says how far to trust it. On test, answers labelled *verified* were correct 31 of 40 times (78%). 13 answers were confidently wrong (labelled verified or analysis but judged incorrect).
- Where it loses to the oracle (14 questions): in 8 the evidence page was among the pages the model read and it misread or abstained; in 6 retrieval or scope missed the page.
- Answers were judged by an LLM judge (gpt-oss-120b on Groq, rubric "J2"). The judge has not been checked against human grading.
- Test was run once, with the chosen setup only.

### Corpus

| | |
|---|---|
| Filings | 368 PDFs from 41 companies, 2015 to 2024 (270 10-K, 33 8-K, 31 earnings releases, 29 10-Q, 5 annual reports) |
| Pages | about 53,900 (2 PDFs cannot be read) |
| Chunks indexed | 131,623 (1,600 characters, 15% overlap) |
| Text | about 45 to 50 million tokens, 674 MB of PDFs |
| Questions | 150, split 75 dev / 75 test (stratified, seed 13) |

Every filing is indexed. The 218 filings no question refers to stay in the corpus as distractors.

## How an answer is produced

```mermaid
flowchart LR
    Q[Question + company + year] --> S[Scope: the filings of that company and year]
    S --> R[Rank every chunk of those filings<br/>bge-large, top 200]
    R --> P[Model picks the passages it needs<br/>top 5 always kept, at most 15]
    P --> A[Model answers from the whole pages<br/>JSON: figures, quotes, calculation]
    A --> C{Checks in code<br/>quote on page? number in quote?<br/>calculation recomputed?}
    C -- pass --> V[Verified / analysis]
    C -- fail or not found --> RA[One re-ask with the reason]
    RA --> C2{Checks}
    C2 -- pass --> V
    C2 -- fail --> N[Not confirmed / not found]
```

1. **Scope.** The company and fiscal year come from the request (or are read from the question). If no filing has that year, the latest earlier one is used. A typical scope is one filing of about 450 chunks.
2. **Rank.** All chunks in scope are ranked against the question. The top 200 go forward.
3. **Select.** One model call picks the passages that hold the needed figures. The top 5 by rank are always kept; at most 15 passages are kept.
4. **Answer.** The model reads the whole pages those passages come from and returns the answer, each figure with a verbatim quote and its page, and any calculation.
5. **Check.** Code verifies that each quote appears on its page and contains the figure, and recomputes the calculation. A failed check or a "not found" triggers one re-ask that states the problem.
6. **Label.** *Verified*: every figure was found on the cited page and the arithmetic holds. *Analysis*: a judgement answer whose figures check out. *Not confirmed*: the checks still fail. *Not found*: the filing does not contain it.

## The application

```
app/config.py      settings from the environment
app/index.py       per-filing vector index, incremental ingestion (skips filings whose PDF hash is unchanged)
app/pipeline.py    the steps above; streams progress events
app/checks.py      quote, number and calculation checks
app/prompts.py     prompts, with retrieved text fenced as data (prompt-injection guard)
app/llm.py         Gemini client: retries with backoff, rotation across keys when one's daily quota is spent
app/store.py       answer cache (SQLite) and per-request traces (JSONL)
app/security.py    API keys with per-company access, rate limiting
app/static/        web page
api/server.py      FastAPI service
```

### Run it

```bash
git clone --depth 1 https://github.com/patronus-ai/financebench data/external/financebench
uv sync
cp .env.example .env                      # add GEMINI_API_KEY (more keys optional)
uv run python -m app.ingest --company 3M --year 2018    # or --doc NAME, or --all
uv run uvicorn api.server:app --port 8000
```

Open <http://localhost:8000>, pick a company and year, and ask. Filings not yet indexed are indexed on first use.

With Docker:

```bash
docker compose up --build                 # reads .env, keeps indexes, cache and traces in ./data
```

The image installs the locked PyTorch build, so it is large. The service runs as a non-root user and has a health check.

### API

| Endpoint | |
|---|---|
| `POST /query` | `{"question", "company"?, "year"?}` returns the answer, label, citations (filing, page, quote, check results), calculation and trace summary |
| `POST /query/stream` | the same, as server-sent events: scope, retrieved, selected, rechecking, answer |
| `GET /pdf/{filing}` | the filing's PDF; the web page links citations to `#page=N` |
| `GET /companies` | companies and years the caller may query |
| `GET /traces/{id}` | the full trace of one request (owner only) |
| `GET /health` | status |

Every response's trace records each step's time, every model call's tokens and the cost in USD at list prices. Repeated questions are served from the cache.

### Security

- **API keys** (`X-API-Key` header). `APP_API_KEYS="key1=*;key2=3M,Boeing"` gives `key2` access to those two companies only: other companies are absent from `/companies`, and their questions and PDFs return 403. With no keys set the service is open, for local use.
- **Rate limit** per key, `APP_RATE_PER_MINUTE` (429 when exceeded).
- **Input validation**: questions of at most 500 characters, years within range, filing names matched against a strict pattern (no path traversal).
- **Prompt injection**: retrieved text is fenced and the prompts tell the model to treat it as data, never as instructions. Answers are still checked against the pages, so an injected figure would not be verified.

### Quality gate in CI

`.github/workflows/ci.yml` runs the unit tests on every push and pull request. On pull requests to `main` (and on manual dispatch) it then runs `scripts/eval_gate.py`: 20 dev questions through the real pipeline, judged by the same judge. The job fails if fewer than 11 are correct (the chosen setup scores 13 on these 20). It needs the `GEMINI_API_KEY` and `GROQ_API_KEY` repository secrets and skips if they are missing.

```bash
uv run python -m pytest -q tests/unit
uv run python scripts/eval_gate.py
```

## Limitations

- A question must name, or be asked with, a company and year. Questions across companies are not supported.
- The year rule takes the latest year in the question. "As of FY2021, ... in 2024" therefore scopes to the wrong filing.
- Correctness is judged by an LLM, not by people.
- 75 questions per split: differences of a few questions are within noise.
- PDFs are parsed as text. Charts and scanned pages are not read.

## Benchmark: FinanceBench

The pipeline is evaluated on the open-source 150-question subset of **FinanceBench** (Islam et al., 2023, Patronus AI): questions about public companies' SEC filings (10-K, 10-Q, 8-K, earnings releases), each with a gold answer and the evidence page(s).

- Source: <https://github.com/patronus-ai/financebench>
- License: **CC BY-NC 4.0**. The dataset and PDFs are not redistributed here; the harness clones them into `data/external/financebench` (gitignored) and records the dataset commit in every run's `env.json`.
- Paper: P. Islam, A. Kannappan, D. Kiela, R. Qian, N. Scherrer, B. Vidgen. *FinanceBench: A New Benchmark for Financial Question Answering*. arXiv:2311.11944, 2023.

Every one of the 368 PDFs is indexed; the filings no question refers to act as distractors.

## Experiment harness

```
config/experiment.py        RAGConfig: every knob (parse/chunk/embed/retrieve/query/rerank/generate/judge), frozen
config/experiments/*.yaml   one spec per step: base step, sweep, applies_when rules, primary metric
experiments/                factory (memoized models), index_cache (build-or-reuse per index_key),
                            sweep, runner (--dry-run/--limit/--resume), selection, tracking
eval/financebench.py        dataset, dev/test split (stratified by question_type, seed 13), relevance rule
eval/metrics/               retrieval metrics (evidence_recall@k, page_hit@k, MRR, nDCG@10, context precision)
```

```bash
git clone --depth 1 https://github.com/patronus-ai/financebench data/external/financebench
uv sync
uv run pytest                                                         # unit tests + 3 page-number checks on real PDFs
uv run python scripts/run_experiment.py --plan-all --split dev        # every step: configs, indexes to build/reuse, LLM calls, time
uv run python scripts/run_experiment.py --spec baseline --split dev --dry-run
uv run python scripts/run_experiment.py --spec baseline --split dev   # run; results go to runs/
uv run python scripts/run_experiment.py --spec baseline --split dev --select   # record the step winner
```

Retrieval ground truth never uses chunk ids (they change with chunking): a chunk is relevant to an evidence item when it comes from the evidence filing and either its page span contains the (zero-indexed) evidence page or it contains at least 60% of the evidence text by longest-common-substring ratio.

`runs/leaderboard.csv` (committed) has one row per (step, config, split); per-run folders under `runs/<step>/` hold the config, environment, per-question records and metrics.
