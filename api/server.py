"""HTTP API and web page for cited, checked answers over the filings.

  uv run uvicorn api.server:app --port 8000      then open http://localhost:8000

  GET  /                     the web page
  GET  /health               liveness, model, keys configured
  GET  /companies            companies, their filings, and whether each is indexed
  POST /query                {"question", "company"?, "year"?} -> answer, label, citations, trace
  POST /query/stream         the same, as server-sent events: scope, indexing, retrieved, selected, answer
  GET  /pdf/{doc_name}       the filing's PDF (open with #page=N)
  GET  /traces/{trace_id}    everything one request did

Auth: send X-API-Key (or ?key= for PDF links) when APP_API_KEYS is set.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings
from app.index import FilingIndex
from app.llm import GeminiClient, LLMError, QuotaExhausted
from app.pipeline import AccessDenied, Pipeline, ScopeError
from app.security import RateLimiter, authorise
from app.store import AnswerCache, TraceLog

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
app = FastAPI(title="Filing Q&A", version="1.0")


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    s = get_settings()
    return Pipeline(s, FilingIndex(s), GeminiClient(s.gemini_keys, s.gen_model),
                    AnswerCache(s.cache_path), TraceLog(s.trace_dir))


@lru_cache(maxsize=1)
def get_limiter() -> RateLimiter:
    return RateLimiter(get_settings().rate_per_minute)


class Caller(BaseModel):
    id: str
    companies: frozenset[str] | None = None


def caller(request: Request, settings: Settings = Depends(get_settings)) -> Caller:
    presented = request.headers.get("x-api-key") or request.query_params.get("key")
    ok, companies = authorise(settings.api_keys, presented)
    if not ok:
        raise HTTPException(401, "Missing or unknown API key (X-API-Key).")
    who = presented or (request.client.host if request.client else "anonymous")
    if not get_limiter().allow(who):
        raise HTTPException(429, f"Rate limit: {settings.rate_per_minute} requests per minute.")
    return Caller(id=who, companies=companies)


class Query(BaseModel):
    question: str = Field(min_length=3)
    company: str | None = None
    year: int | None = Field(default=None, ge=1990, le=2035)

    @field_validator("question")
    @classmethod
    def _length(cls, value: str) -> str:
        value = value.strip()
        if len(value) > get_settings().max_question_chars:
            raise ValueError(f"question longer than {get_settings().max_question_chars} characters")
        return value


def _errors(error: Exception) -> HTTPException:
    if isinstance(error, AccessDenied):
        return HTTPException(403, str(error))
    if isinstance(error, ScopeError):
        return HTTPException(422, str(error))
    if isinstance(error, QuotaExhausted):
        return HTTPException(503, "The model's daily quota is spent; try again tomorrow.")
    if isinstance(error, LLMError):
        return HTTPException(502, "The language model did not answer; try again.")
    raise error


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict:
    return {"status": "ok", "model": settings.gen_model, "embedding_model": settings.embed_model,
            "llm_keys": len(settings.gemini_keys), "auth": bool(settings.api_keys)}


@app.get("/companies")
def companies(who: Caller = Depends(caller)) -> list[dict]:
    index = get_pipeline().index
    out: dict[str, list] = {}
    for doc, info in sorted(index.doc_info.items()):
        if doc in index.pdfs and (who.companies is None or info.company in who.companies):
            out.setdefault(info.company, []).append({"doc_name": doc, "doc_type": info.doc_type, "year": info.year,
                                                     "indexed": index.is_indexed(doc)})
    return [{"company": c, "years": sorted({f["year"] for f in fs}), "filings": fs} for c, fs in out.items()]


@app.post("/query")
def query(body: Query, who: Caller = Depends(caller)) -> dict:
    try:
        return get_pipeline().answer(body.question, body.company, body.year, who.companies, who.id)
    except Exception as error:  # noqa: BLE001 - mapped to HTTP errors, unknown ones re-raised
        raise _errors(error)


@app.post("/query/stream")
def query_stream(body: Query, who: Caller = Depends(caller)) -> StreamingResponse:
    def events():
        try:
            for event in get_pipeline().run(body.question, body.company, body.year, who.companies, who.id):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as error:  # noqa: BLE001
            try:
                http = _errors(error)
                detail = {"type": "error", "status": http.status_code, "detail": http.detail}
            except Exception:  # noqa: BLE001
                detail = {"type": "error", "status": 500, "detail": "Internal error"}
            yield f"data: {json.dumps(detail)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/pdf/{doc_name}")
def pdf(doc_name: str, who: Caller = Depends(caller)) -> FileResponse:
    index = get_pipeline().index
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", doc_name) or doc_name not in index.pdfs:
        raise HTTPException(404, "No such filing.")
    info = index.doc_info.get(doc_name)
    if who.companies is not None and (info is None or info.company not in who.companies):
        raise HTTPException(403, "This key may not open that filing.")
    return FileResponse(index.pdfs[doc_name], media_type="application/pdf")


@app.get("/traces/{trace_id}")
def trace(trace_id: str, who: Caller = Depends(caller), settings: Settings = Depends(get_settings)) -> dict:
    if not re.fullmatch(r"[0-9a-f]{12}", trace_id):
        raise HTTPException(404, "No such trace.")
    record = get_pipeline().traces.load(trace_id)
    if record is None or (settings.api_keys and record.get("caller") != who.id):
        raise HTTPException(404, "No such trace.")
    return record
