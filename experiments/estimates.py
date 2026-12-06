"""Cost estimates for --dry-run, calibrated on this repo's dev container.

Measured 2026-12-06 on a 4-vCPU, CPU-only container (torch 4 threads), 800-char
chunks, batch 32. Re-measure if the hardware changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from config.experiment import RAGConfig

EMBED_CHUNKS_PER_SEC_AT_800 = {
    "BAAI/bge-small-en-v1.5": 58.0,
    "BAAI/bge-base-en-v1.5": 17.0,
    "BAAI/bge-large-en-v1.5": 5.2,
}
RERANK_PAIRS_PER_SEC_AT_800 = {"BAAI/bge-reranker-base": 15.0}

# GPU (T4, fp16): NOT measured yet - rough figures until a Kaggle run logs real
# throughput (the index build log prints chunks/s).
GPU_EMBED_CHUNKS_PER_SEC_AT_800 = {
    "BAAI/bge-small-en-v1.5": 1200.0,
    "BAAI/bge-base-en-v1.5": 450.0,
    "BAAI/bge-large-en-v1.5": 150.0,
}
GPU_RERANK_PAIRS_PER_SEC_AT_800 = {"BAAI/bge-reranker-base": 400.0}


def _on_gpu() -> bool:
    from experiments.factory import runtime_info

    return runtime_info()["device"] == "cuda"
PARSE_SEC_PER_PAGE = {"pypdf": 0.032, "pdfplumber": 0.117}
PARSE_WORKERS = 4
MAX_EMBED_CHARS = 2000  # ~512 tokens: bge truncates beyond this

# Corpus totals measured with pypdf over all 368 PDFs (used until a parse cache exists).
DEFAULT_CORPUS = {"documents": 368, "pages": 53901, "chars": 53901 * 3278}


@dataclass(frozen=True)
class CorpusStats:
    documents: int
    pages: int
    chars: int

    @classmethod
    def load(cls, cache_dir: Path | None) -> "CorpusStats":
        if cache_dir is not None and (cache_dir / "corpus_stats.json").exists():
            return cls(**json.loads((cache_dir / "corpus_stats.json").read_text()))
        return cls(**DEFAULT_CORPUS)


def estimate_chunks(config: RAGConfig, corpus: CorpusStats) -> tuple[int, float]:
    """(number of chunks, mean chars per chunk).

    Calibrated on the pypdf parse (181M chars, 53,901 pages): recursive 500/800/1600
    gave 419k/260k/129k chunks (chars / stride / 0.98), page gave 53.5k
    chunks of ~3,370 chars, section-aware ~1% more chunks than recursive.
    """
    if config.chunk.strategy == "page":
        return int(corpus.pages * 0.993), corpus.chars / max(corpus.pages, 1)
    size = config.chunk.size
    stride = max(1, size - config.chunk.overlap)
    count = int(corpus.chars / (stride * 0.98))
    if config.chunk.strategy == "section":
        count = int(count * 1.01)
    return count, size * 0.92


def embed_seconds(config: RAGConfig, n_chunks: int, mean_chars: float) -> float:
    table = GPU_EMBED_CHUNKS_PER_SEC_AT_800 if _on_gpu() else EMBED_CHUNKS_PER_SEC_AT_800
    rate = table.get(config.embed.model)
    if rate is None:
        return float("nan")
    cost_factor = min(mean_chars, MAX_EMBED_CHARS) / 800
    return n_chunks * cost_factor / rate


def parse_seconds(parser: str, pages: int) -> float:
    return pages * PARSE_SEC_PER_PAGE.get(parser, 0.1) / PARSE_WORKERS


def rerank_seconds_per_query(config: RAGConfig, mean_chars: float) -> float:
    if not config.rerank.model:
        return 0.0
    table = GPU_RERANK_PAIRS_PER_SEC_AT_800 if _on_gpu() else RERANK_PAIRS_PER_SEC_AT_800
    rate = table.get(config.rerank.model, 15.0)
    return config.retrieve.candidates_k * min(mean_chars, MAX_EMBED_CHARS) / 800 / rate


def human_seconds(seconds: float) -> str:
    if seconds != seconds:  # NaN
        return "?"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"
