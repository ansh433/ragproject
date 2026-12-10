"""Answer cache (SQLite) and request traces (one JSON line per request, by day)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


class AnswerCache:
    """Answers keyed by question, filings searched, model and prompt version. Repeat questions cost nothing."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT, at REAL)")
        self._lock = threading.Lock()

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM answers WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)", (key, json.dumps(value), time.time()))
            self._db.commit()


class Trace:
    """What one request did: each step's time, every model call's tokens, and what was retrieved and sent."""

    def __init__(self, question: str):
        self.id = uuid.uuid4().hex[:12]
        self.question = question
        self.started = time.monotonic()
        self.at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.steps: list[dict] = []
        self.calls: list[dict] = []
        self.details: dict = {}

    def step(self, name: str, seconds: float, **extra) -> None:
        self.steps.append({"step": name, "seconds": round(seconds, 3), **extra})

    def call(self, purpose: str, info) -> None:
        self.calls.append({"purpose": purpose, "seconds": info.seconds, "input_tokens": info.input_tokens,
                           "output_tokens": info.output_tokens, "thinking_tokens": info.thinking_tokens})

    def summary(self, price_in: float, price_out: float) -> dict:
        tin = sum(c["input_tokens"] for c in self.calls)
        tout = sum(c["output_tokens"] + c["thinking_tokens"] for c in self.calls)
        return {"trace_id": self.id, "total_seconds": round(time.monotonic() - self.started, 3),
                "steps": self.steps, "llm_calls": len(self.calls), "input_tokens": tin, "output_tokens": tout,
                "cost_usd": round((tin * price_in + tout * price_out) / 1e6, 5)}

    def to_dict(self, price_in: float, price_out: float) -> dict:
        return {"at": self.at, "question": self.question, **self.summary(price_in, price_out),
                "calls": self.calls, "details": self.details}


class TraceLog:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def save(self, record: dict) -> None:
        path = self.directory / f"{record['at'][:10]}.jsonl"
        with self._lock, path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load(self, trace_id: str) -> dict | None:
        for path in sorted(self.directory.glob("*.jsonl"), reverse=True):
            for line in path.open(encoding="utf-8"):
                if f'"trace_id": "{trace_id}"' in line:
                    return json.loads(line)
        return None
