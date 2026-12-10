"""API keys with per-company access, and a per-caller rate limit."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    """At most `per_minute` requests per caller in any 60-second window."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, caller: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[caller]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


def authorise(api_keys: dict, presented: str | None) -> tuple[bool, frozenset[str] | None]:
    """(allowed, companies this caller may see; None = all). With no keys configured, everyone may call."""
    if not api_keys:
        return True, None
    if presented is None or presented not in api_keys:
        return False, None
    return True, api_keys[presented]
