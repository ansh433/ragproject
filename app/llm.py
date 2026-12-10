"""Gemini client: retries, key rotation on a spent daily quota, and per-call timing and tokens."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class QuotaExhausted(RuntimeError):
    """Every key's daily quota is spent."""


class LLMError(RuntimeError):
    pass


@dataclass
class CallInfo:
    seconds: float
    input_tokens: int
    output_tokens: int
    thinking_tokens: int


class GeminiClient:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, keys: tuple[str, ...] | list[str], model: str, *, timeout: float = 120, attempts: int = 4):
        self.keys = list(keys)
        self.model = model
        self.timeout = timeout
        self.attempts = attempts

    def _post(self, key: str, body: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.URL.format(model=self.model), data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": key, "User-Agent": "ragproject-app/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            try:
                return error.code, json.loads(error.read() or b"{}")
            except json.JSONDecodeError:
                return error.code, {}
        except (TimeoutError, urllib.error.URLError, ConnectionError) as error:
            return 599, {"error": str(error)}

    def generate(self, prompt: str, *, json_output: bool = True, temperature: float = 0.0,
                 max_output: int = 3000) -> tuple[str, CallInfo]:
        if not self.keys:
            raise LLMError("no GEMINI_API_KEY configured")
        config: dict = {"temperature": temperature, "maxOutputTokens": max_output}
        if json_output:
            config["responseMimeType"] = "application/json"
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config}
        attempt = 0
        while True:
            started = time.monotonic()
            status, data = self._post(self.keys[0], body)
            if status == 200:
                meta = data.get("usageMetadata", {})
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                info = CallInfo(round(time.monotonic() - started, 3), meta.get("promptTokenCount") or 0,
                                meta.get("candidatesTokenCount") or 0, meta.get("thoughtsTokenCount") or 0)
                return "".join(p.get("text", "") for p in parts).strip(), info
            text = json.dumps(data)
            if status == 429 and "PerDay" in text:
                self.keys.pop(0)
                if not self.keys:
                    raise QuotaExhausted("every Gemini key's daily quota is spent")
                continue
            attempt += 1
            if status in (429, 500, 502, 503, 504, 599) and attempt < self.attempts:
                match = re.search(r'"retryDelay":\s*"(\d+)s"', text)
                time.sleep(min(int(match.group(1)) + 1 if match else 2 ** attempt, 30))
                continue
            raise LLMError(f"gemini {status}: {text[:300]}")
