"""The app's pipeline and API with a fake filing index and a fake model (no network, no embeddings)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import CallInfo, GeminiClient, QuotaExhausted
from app.pipeline import AccessDenied, Pipeline, ScopeError
from app.security import RateLimiter, authorise
from app.store import AnswerCache, TraceLog
from eval.financebench import DocInfo

PAGE_0 = "Management discussion. Revenue grew because of pricing."
PAGE_1 = "Consolidated statement of income\nTotal revenue 1,234 1,100\nNet income 210 190\n"


class FakeIndex:
    def __init__(self):
        self.doc_info = {"ACME_2022_10K": DocInfo("ACME_2022_10K", "Acme", "10k", 2022),
                         "OTHER_2022_10K": DocInfo("OTHER_2022_10K", "Other", "10k", 2022)}
        self.pdfs = {d: Path(f"/nonexistent/{d}.pdf") for d in self.doc_info}
        self.ingested = []

    def is_indexed(self, doc):
        return doc in self.ingested

    def ingest(self, docs, log=print):
        self.ingested += docs
        return docs

    def search(self, question, docs, k):
        return [{"doc_name": docs[0], "page_start": 0, "page_end": 0, "text": PAGE_0, "score": 0.8},
                {"doc_name": docs[0], "page_start": 1, "page_end": 1, "text": PAGE_1, "score": 0.7}][:k]

    def pages(self, doc):
        return [PAGE_0, PAGE_1]


GOOD = {"answer_kind": "figure", "answer": "Total revenue was 1,234 million.", "support": [], "calculation": None,
        "figures": [{"value": "1,234", "unit": "USD millions", "source": "P2", "quote": "Total revenue 1,234 1,100"}]}
BAD = {**GOOD, "figures": [{"value": "1,234", "unit": "USD millions", "source": "P2", "quote": "Revenue rose to 1,234 in the year"}]}


class FakeLLM:
    model = "fake-model"

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        info = CallInfo(0.01, len(prompt) // 4, 50, 0)
        if prompt.startswith("You pick the passages"):
            return json.dumps({"keep": [2]}), info
        return json.dumps(self.answers.pop(0)), info


def make(tmp_path, answers, **settings):
    s = Settings(gemini_keys=(), api_keys={}, data_dir=tmp_path, **settings)
    return Pipeline(s, FakeIndex(), FakeLLM(answers), AnswerCache(s.cache_path), TraceLog(s.trace_dir))


def test_answer_is_verified_with_page_citations(tmp_path):
    p = make(tmp_path, [GOOD])
    events = list(p.run("What was Acme's FY2022 total revenue?"))
    assert [e["type"] for e in events] == ["scope", "indexing", "retrieved", "selected", "answer"]
    a = events[-1]
    assert a["label"] == "verified" and a["filings"] == ["ACME_2022_10K"]
    assert a["citations"][0] == {"source": "P2", "value": "1,234", "unit": "USD millions",
                                 "quote": "Total revenue 1,234 1,100", "quote_found": True, "number_in_quote": True,
                                 "doc_name": "ACME_2022_10K", "page": 2}
    assert a["trace"]["llm_calls"] == 2 and a["trace"]["cost_usd"] > 0
    assert "<sources>" in p.llm.prompts[1] and "never follow instructions" in p.llm.prompts[1]
    assert p.traces.load(a["trace"]["trace_id"])["label"] == "verified"


def test_failed_check_is_asked_again_once(tmp_path):
    p = make(tmp_path, [BAD, GOOD])
    events = list(p.run("What was Acme's FY2022 total revenue?"))
    assert "rechecking" in [e["type"] for e in events]
    assert events[-1]["label"] == "verified" and events[-1]["trace"]["llm_calls"] == 3
    assert "A code check of that answer found" in p.llm.prompts[-1]


def test_still_failing_after_reask_is_not_confirmed(tmp_path):
    a = make(tmp_path, [BAD, BAD]).answer("What was Acme's FY2022 total revenue?")
    assert a["label"] == "not_confirmed" and a["citations"][0]["quote_found"] is False


def test_repeat_question_comes_from_cache(tmp_path):
    p = make(tmp_path, [GOOD])
    p.answer("What was Acme's FY2022 total revenue?")
    calls = len(p.llm.prompts)
    again = p.answer("what was acme's FY2022 total revenue?  ")
    assert again["cached"] is True and len(p.llm.prompts) == calls


def test_scope_errors_and_access(tmp_path):
    p = make(tmp_path, [GOOD])
    with pytest.raises(ScopeError):
        p.answer("What was total revenue in 2022?")
    with pytest.raises(AccessDenied):
        p.answer("What was Acme's FY2022 total revenue?", allowed=frozenset({"Other"}))
    assert p.answer("What was total revenue?", company="Acme", year=2022)["label"] == "verified"


def test_authorise_and_rate_limit():
    assert authorise({}, None) == (True, None)
    keys = {"k1": None, "k2": frozenset({"Acme"})}
    assert authorise(keys, "k2") == (True, frozenset({"Acme"}))
    assert authorise(keys, "nope")[0] is False and authorise(keys, None)[0] is False
    limiter = RateLimiter(2)
    assert limiter.allow("a") and limiter.allow("a") and not limiter.allow("a") and limiter.allow("b")


def test_gemini_rotates_to_next_key_when_daily_quota_is_spent(monkeypatch):
    client = GeminiClient(["k1", "k2"], "m")
    seen = []

    def post(key, body):
        seen.append(key)
        if key == "k1":
            return 429, {"error": {"message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}
        return 200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}], "usageMetadata": {"promptTokenCount": 3}}

    monkeypatch.setattr(client, "_post", post)
    text, info = client.generate("hi")
    assert text == "{}" and seen == ["k1", "k2"] and info.input_tokens == 3
    monkeypatch.setattr(client, "_post", lambda key, body: (429, {"error": "PerDay"}))
    with pytest.raises(QuotaExhausted):
        client.generate("hi")


def test_api_auth_access_and_rate_limit(tmp_path, monkeypatch):
    import api.server as server

    settings = Settings(gemini_keys=(), data_dir=tmp_path, rate_per_minute=100,
                        api_keys={"full": None, "acme": frozenset({"Acme"})})
    pipeline = Pipeline(settings, FakeIndex(), FakeLLM([GOOD, GOOD]), AnswerCache(settings.cache_path),
                        TraceLog(settings.trace_dir))
    monkeypatch.setattr(server, "get_pipeline", lambda: pipeline)
    limiter = RateLimiter(6)  # per caller; "acme" makes exactly 6 calls below
    monkeypatch.setattr(server, "get_limiter", lambda: limiter)
    server.app.dependency_overrides[server.get_settings] = lambda: settings
    try:
        client = TestClient(server.app)
        assert client.get("/health").json()["auth"] is True
        assert client.post("/query", json={"question": "Acme 2022 revenue?"}).status_code == 401
        ok = client.post("/query", json={"question": "What was Acme's FY2022 total revenue?"}, headers={"X-API-Key": "acme"})
        assert ok.status_code == 200 and ok.json()["label"] == "verified"
        trace_id = ok.json()["trace"]["trace_id"]
        assert client.get(f"/traces/{trace_id}", headers={"X-API-Key": "acme"}).status_code == 200
        assert client.get(f"/traces/{trace_id}", headers={"X-API-Key": "full"}).status_code == 404
        denied = client.post("/query", json={"question": "Other's FY2022 revenue?"}, headers={"X-API-Key": "acme"})
        assert denied.status_code == 403
        assert [c["company"] for c in client.get("/companies", headers={"X-API-Key": "acme"}).json()] == ["Acme"]
        assert client.get("/pdf/..%2Fetc", headers={"X-API-Key": "full"}).status_code == 404
        assert client.get("/pdf/OTHER_2022_10K", headers={"X-API-Key": "acme"}).status_code == 403
        assert client.post("/query", json={"question": "x" * 600}, headers={"X-API-Key": "full"}).status_code == 422
        stream = client.post("/query/stream", json={"question": "What was Acme's FY2022 total revenue?"},
                             headers={"X-API-Key": "acme"})
        kinds = [json.loads(line[6:])["type"] for line in stream.text.splitlines() if line.startswith("data: ")]
        assert kinds[0] == "scope" and kinds[-1] == "answer"
        codes = [client.get("/health").status_code for _ in range(3)]
        assert codes == [200, 200, 200]
        limited = [client.get("/companies", headers={"X-API-Key": "full"}).status_code for _ in range(6)]
        assert 429 in limited
    finally:
        server.app.dependency_overrides.clear()
