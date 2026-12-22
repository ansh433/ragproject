# Filing Q&A: a RAG system for SEC filings, measured on FinanceBench

Ask a question about a company's SEC filing and get an answer with page citations. Code checks that each quote is on the cited page and recomputes the arithmetic.

I built it one measured step at a time, over all 368 FinanceBench PDFs, and kept half the questions held out. This README covers what worked, what didn't, and what I learned.

## Results

![Share of FinanceBench questions judged correct, by setup, on dev and test](docs/results.png)

| Setup | Dev (75 questions) | Test (75 questions) |
|---|---|---|
| No context (model alone) | 11 (14.7%) | 8 (10.7%) |
| Plain RAG: top 20 chunks | 50 (66.7%) | 51 (68.0%) |
| RAG + `bge-reranker-large`: top 20 chunks | 56 (74.7%) | 46 (61.3%) |
| **Final pipeline** | 61 (81.3%) | **51 (68.0%)** |
| Oracle: model given the gold evidence pages | 64 (85.3%) | 63 (84.0%) |

**The number to quote is 68.0% on test** (95% CI 57% to 77%).

- **The final pipeline did not beat plain RAG on held-out questions.** On dev it led by 11 questions. On test they tied, each winning 4 that the other lost.
- **It is 16 points behind the oracle on test** (paired exact McNemar p = 0.004).
- **What it adds is checkable answers.** On test, answers labelled *verified* were right 31 times out of 40 (78%).

Generator: Gemini 3.5 Flash-Lite. Judge: gpt-oss-120b, with matching numeric answers accepted by code.

## What I learned

**1. A dev score is not a result.** I picked the final pipeline from several setups on 75 dev questions, and its 81.3% became 68.0% on test. Without the held-out half, I would have published the wrong number.

**2. Narrowing the search beat every model change.** Restricting search to the filings of the company and year in the question took recall@5 from 0.260 to 0.469, with everything else fixed. No parser, chunking, embedding or reranker change came close.

**3. A reranker can make retrieval worse.** `bge-reranker-base` cut dev recall@5 from 0.480 to 0.387. `bge-reranker-large` looked better on dev (50 to 56 correct answers), then worse on test (51 to 46). Neither answer difference is statistically significant, so I left the reranker out.

**4. Finding the page is only half the problem.** On test, the final pipeline had the evidence in context for 63 of 75 questions and got 46 of those right. Of the 14 questions only the oracle got right, 8 had the evidence in context.

**5. Checks catch invented figures, not wrong choices.** Code can prove a number is on the page and the sum is right. It cannot tell whether that was the right number to use. On test, 13 answers passed every check and were still judged wrong.

**6. More model calls did not mean better answers.** Adding a majority vote over three answers scored 56 on dev, against 57 without it, at about 2.5 times the cost.

## How each retrieval step did

Share of evidence found in the top 5 chunks (recall@5), on dev:

| Step | Tried | Kept | Recall@5 |
|---|---|---|---|
| Baseline | pypdf, 800-character chunks, hybrid search, `bge-reranker-base` | | 0.156 |
| Parsing | pdfplumber, with inline or markdown tables | pdfplumber, inline tables | 0.207 |
| Search | vector, BM25, hybrid; 10, 20 or 50 candidates; with and without company and year scope | vector, 10 candidates, scoped | 0.469 |
| Chunking | 800 or 1,600 characters, page, section | 1,600 characters | 0.458 |
| Embedding | `bge-base` against `bge-large` | `bge-large` (`bge-base` scored 0.387) | 0.458 |
| Reranking | none, `bge-reranker-base`, `-large`, `-v2-m3`; 50, 200 or all candidates | none | 0.480 |
| **Held-out test** | the kept setup | | **0.520** |

The chunking options were statistically tied (0.458 to 0.491). I kept 1,600 characters because it nearly halves the index, from 252,120 chunks to 131,623.

Recall@5 is low, but recall@200 is 0.973 on dev. That is why the final pipeline keeps 200 chunks and lets the model choose from them.

Every retrieval run, with confidence intervals and latency, is in [`runs/leaderboard.csv`](runs/leaderboard.csv). Answers and verdicts are in [`results/p2_gen`](results/p2_gen).

## How it works

```mermaid
flowchart LR
    Q[Question] --> S[Scope to<br/>company + year]
    S --> R[Rank chunks<br/>keep top 200]
    R --> P[Model picks<br/>up to 15 passages]
    P --> A[Model answers from<br/>the whole pages]
    A --> C{Code checks quotes,<br/>numbers, arithmetic}
    C -- pass --> V[Verified / Analysis]
    C -- fail --> X[Ask once more,<br/>with the reason]
    X --> D{Check again}
    D -- pass --> V
    D -- fail --> N[Not confirmed / Not found]
```

- **Verified:** every figure is on its cited page and the arithmetic holds.
- **Analysis:** a judgement answer whose quotes and figures check out.
- **Not confirmed:** the checks still fail after the second try.
- **Not found:** the model did not find the answer in the filing.

On test, the pipeline cost about $0.03 per question at list prices, with a median of 3.9 seconds.

## Run it

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```bash
git clone https://github.com/ansh433/ragproject && cd ragproject
git clone --depth 1 https://github.com/patronus-ai/financebench data/external/financebench
uv sync
cp .env.example .env        # add your GEMINI_API_KEY
uv run python -m app.ingest --company 3M --year 2018
uv run uvicorn api.server:app --port 8000
```

Open <http://localhost:8000>, pick a company and year, and ask. Or, after cloning the dataset and creating `.env`, use `docker compose up --build`.

The service also has API keys with per-company access, rate limiting, an answer cache and a trace of every request. Set `APP_API_KEYS` before exposing it: with no keys set, it is open to anyone.

## Reproduce the experiments

```bash
uv run python scripts/run_experiment.py --plan-all --split dev               # list every step and its cost
uv run python scripts/run_experiment.py --spec baseline --split dev          # run one step
uv run python scripts/run_experiment.py --spec baseline --split dev --select # record its winner
uv run python scripts/run_p2_gen.py --summary-only                           # rebuild answer summaries from saved results
uv run pytest tests/unit
```

| Path | Contents |
|---|---|
| `app/`, `api/` | The question-answering service and web page |
| `config/experiments/` | One YAML file per step, plus each step's recorded winner |
| `experiments/`, `eval/` | Sweep runner, index cache, dataset split and metrics |
| `scripts/` | Experiment, Kaggle and evaluation entry points |
| `results/`, `runs/` | Saved answers, verdicts and the retrieval leaderboard |

## Limitations

- **Small sample.** With 75 questions per split, a gap of a few questions is noise.
- **The judge is a model.** Its verdicts have not been checked against human grading.
- **Test was not fully unseen.** The final pipeline ran on test once. The simpler setups had already been scored there before I designed it.
- **Scoping needs a company and year.** FinanceBench questions usually name both. Questions across companies are not supported.
- **Keyword search got a partial trial.** BM25 and hybrid were only tested in front of `bge-reranker-base`, which later proved harmful.
- **Text only.** Charts and scanned pages are not read.

## Dataset

[FinanceBench](https://github.com/patronus-ai/financebench) by Patronus AI ([Islam et al., 2023](https://arxiv.org/abs/2311.11944)), 150-question open-source subset, licensed CC BY-NC 4.0. The PDFs are not included here. The files in `results/` contain FinanceBench questions, gold answers and filing excerpts, and stay under that license.
