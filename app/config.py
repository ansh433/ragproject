"""Settings for the question-answering app, read from the environment (and .env).

  GEMINI_API_KEY, GEMINI_API_KEY_2, ...   generator keys, used in order when one's daily quota is spent
  APP_GEN_MODEL                            default gemini-3.5-flash-lite (the model the experiments used)
  APP_EMBED_MODEL                          default BAAI/bge-large-en-v1.5 (same as the experiments)
  APP_API_KEYS                             "key1=*;key2=3M,Boeing": who may call the API and which
                                           companies each key may see; empty = no auth (local use)
  APP_RATE_PER_MINUTE                      requests per minute per key or client address (default 20)
  APP_DATA_DIR                             where indexes, cache and traces live (default ./data)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# The pipeline that won experiment 2 on dev (setup C); see README.
PARSE = {"parser": "pdfplumber", "tables": "inline"}
CHUNK = {"strategy": "recursive", "size": 1600, "overlap_ratio": 0.15, "prefix": "title"}
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PRICE_IN, PRICE_OUT = 0.30, 2.50  # USD per 1M tokens, Gemini 3.5 Flash-Lite list price (third-party trackers)


def _parse_api_keys(raw: str) -> dict[str, frozenset[str] | None]:
    """'key1=*;key2=3M,Boeing' -> {'key1': None (all companies), 'key2': {'3M', 'Boeing'}}."""
    keys: dict[str, frozenset[str] | None] = {}
    for part in raw.split(";"):
        if "=" not in part:
            continue
        key, scope = (s.strip() for s in part.split("=", 1))
        if key:
            keys[key] = None if scope in ("", "*") else frozenset(c.strip() for c in scope.split(",") if c.strip())
    return keys


@dataclass(frozen=True)
class Settings:
    gen_model: str = field(default_factory=lambda: os.getenv("APP_GEN_MODEL", "gemini-3.5-flash-lite"))
    embed_model: str = field(default_factory=lambda: os.getenv("APP_EMBED_MODEL", "BAAI/bge-large-en-v1.5"))
    gemini_keys: tuple[str, ...] = field(default_factory=lambda: tuple(
        k for k in [os.getenv("GEMINI_API_KEY")] + [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(2, 10)] if k))
    api_keys: dict = field(default_factory=lambda: _parse_api_keys(os.getenv("APP_API_KEYS", "")))
    rate_per_minute: int = field(default_factory=lambda: int(os.getenv("APP_RATE_PER_MINUTE", "20")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("APP_DATA_DIR", str(ROOT / "data"))))
    net: int = 200            # chunks the selector reads
    always_keep: int = 5      # top chunks always passed on
    select_min: int = 3       # the selector must add at least this many
    select_cap: int = 15      # most chunks passed to the answer step
    max_question_chars: int = 500

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes" / "app"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache" / "answers.sqlite"

    @property
    def trace_dir(self) -> Path:
        return self.data_dir / "traces"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
