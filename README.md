# rag

A retrieval-augmented generation pipeline (Chroma + sentence-transformers + BM25 + cross-encoder reranking + Gemini), tuned on a public benchmark with a logged, config-driven experiment harness.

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

## Results

Pending: tuning runs on the dev split, then one held-out test run of the baseline and the final config.
