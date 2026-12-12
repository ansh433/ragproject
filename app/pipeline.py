"""Question -> cited, checked answer. The setup that won experiment 2 on dev (setup C):

  1 scope     company and year from the question (or chosen by the user); if no
              filing has that year, the company's latest earlier year
  2 search    every chunk of the filings in scope, ranked; keep the top 200
  3 select    the model picks the passages needed; the top 5 are always kept
  4 answer    from the whole pages of the kept passages, as JSON with exact quotes
  5 check     quotes found on the cited page, each figure in its quote,
              calculations recomputed (app.checks); a failed check or a
              "not found" is sent back once with what the check found
  6 label     verified / analysis / not_confirmed / not_found

`run` yields progress events and ends with the answer; `answer` returns just the answer.
"""

from __future__ import annotations

import json
import re
import time
from typing import Iterator

from app.checks import check_answer
from app.config import PRICE_IN, PRICE_OUT, Settings
from app.llm import GeminiClient
from app.prompts import ANSWER_PROMPT, PROMPT_VERSION, REASK_FAILED, REASK_NOT_FOUND, SELECT_PROMPT
from app.store import AnswerCache, Trace, TraceLog
from eval.financebench import extract_scope, resolve_scope

LABEL_TEXT = {
    "verified": "Verified: every figure was found on the cited page and any calculation was recomputed",
    "analysis": "Analysis: grounded in quoted text; the judgement itself is not machine-checkable",
    "not_confirmed": "Not confirmed: the checks could not confirm this answer; read the cited pages",
    "not_found": "Not found in the filings searched",
}


class ScopeError(ValueError):
    pass


class AccessDenied(PermissionError):
    pass


def parse_json(raw: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    for candidate in (text, (re.search(r"\{.*\}", text, flags=re.S) or [None])[0]):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def parse_keep(raw: str, n: int) -> list[int] | None:
    parsed = parse_json(raw)
    if not parsed or not isinstance(parsed.get("keep"), list):
        return None
    kept: list[int] = []
    for value in parsed["keep"]:
        try:
            number = int(str(value).strip().lstrip("[C").rstrip("]"))
        except ValueError:
            continue
        if 1 <= number <= n and number not in kept:
            kept.append(number)
    return kept


def problems_of(check: dict) -> str:
    lines = [check["reason"]]
    for f in check["figures"]:
        if f.get("quote_status") not in {"exact", "row_match"}:
            lines.append(f'quote "{str(f.get("quote", ""))[:80]}" was {f.get("quote_status")} in source {f.get("source")}')
        elif f.get("number_status") not in {"match", "n/a"}:
            lines.append(f'value {f.get("value")} is not in its quote "{str(f.get("quote", ""))[:80]}"')
    if check.get("calc") and check["calc"] != "recomputed":
        lines.append(f"calculation check: {check['calc']}")
    return "; ".join(lines)


def label_of(check: dict) -> str:
    return "not_confirmed" if check["tier"] in {"needs_check", "unverified"} else check["tier"]


class Pipeline:
    def __init__(self, settings: Settings, index, llm: GeminiClient, cache: AnswerCache | None = None,
                 traces: TraceLog | None = None):
        self.settings = settings
        self.index = index
        self.llm = llm
        self.cache = cache
        self.traces = traces
        self.companies = sorted({info.company for info in index.doc_info.values()})

    # ------------------------------------------------------------ steps

    def scope(self, question: str, company: str | None, year: int | None,
              allowed: frozenset[str] | None) -> tuple[dict, list[str]]:
        found = extract_scope(question, self.companies)
        scope = {"company": company or found.get("company"), "year": year or found.get("year")}
        scope = {k: v for k, v in scope.items() if v is not None}
        if "company" not in scope:
            raise ScopeError("Could not tell which company the question is about; choose one.")
        if scope["company"] not in self.companies:
            raise ScopeError(f"Unknown company: {scope['company']}")
        if allowed is not None and scope["company"] not in allowed:
            raise AccessDenied(f"This key may not query {scope['company']}.")
        scope = resolve_scope(scope, list(self.index.doc_info.values()))
        docs = sorted(d for d, info in self.index.doc_info.items()
                      if info.company == scope["company"] and scope.get("year") in (None, info.year)
                      and d in self.index.pdfs)
        if not docs:
            raise ScopeError(f"No filings for {scope['company']} {scope.get('year', '')}".strip())
        return scope, docs

    def _call(self, trace: Trace, purpose: str, prompt: str, **kwargs) -> str:
        raw, info = self.llm.generate(prompt, **kwargs)
        trace.call(purpose, info)
        return raw

    def _pages(self, chunks: list[dict]) -> list[tuple[str, int, str]]:
        seen, out = set(), []
        for chunk in chunks:
            pages = self.index.pages(chunk["doc_name"])
            for page in range(chunk["page_start"], chunk["page_end"] + 1):
                if (chunk["doc_name"], page) not in seen and 0 <= page < len(pages):
                    seen.add((chunk["doc_name"], page))
                    out.append((chunk["doc_name"], page, pages[page]))
        return out

    # ------------------------------------------------------------ run

    def run(self, question: str, company: str | None = None, year: int | None = None,
            allowed: frozenset[str] | None = None, caller: str | None = None) -> Iterator[dict]:
        trace = Trace(question)
        s = self.settings

        started = time.monotonic()
        scope, docs = self.scope(question, company, year, allowed)
        trace.step("scope", time.monotonic() - started, scope=scope, filings=docs)
        yield {"type": "scope", "scope": scope, "filings": docs}

        cache_key = AnswerCache.key(question.strip().lower(), docs, self.llm.model, PROMPT_VERSION)
        if self.cache and (hit := self.cache.get(cache_key)):
            yield {"type": "answer", **hit, "cached": True}
            return

        missing = [d for d in docs if not self.index.is_indexed(d)]
        if missing:
            yield {"type": "indexing", "filings": missing}
            started = time.monotonic()
            self.index.ingest(missing, log=lambda _: None)
            trace.step("index", time.monotonic() - started, filings=missing)

        started = time.monotonic()
        top = self.index.search(question, docs, s.net)
        trace.step("search", time.monotonic() - started, chunks=len(top), top_score=top[0]["score"] if top else None)
        yield {"type": "retrieved", "chunks": len(top)}

        started = time.monotonic()
        passages = "\n\n".join(f"[{i}] {c['doc_name']}, page {c['page_start'] + 1}\n{c['text'].strip()}"
                               for i, c in enumerate(top, start=1))
        picked = None
        for _ in range(2):
            raw = self._call(trace, "select", SELECT_PROMPT.format(question=question, passages=passages,
                                                                   least=s.select_min, most=s.select_cap - s.always_keep),
                             max_output=600)
            picked = parse_keep(raw, len(top))
            if picked is not None:
                break
        kept = list(dict.fromkeys(list(range(1, min(s.always_keep, len(top)) + 1)) + (picked or [])))[:s.select_cap]
        chosen = [top[i - 1] for i in kept]
        pages = self._pages(chosen)
        trace.step("select", time.monotonic() - started, picked=picked, kept=kept, pages=len(pages))
        yield {"type": "selected", "passages": len(kept), "pages": len(pages)}

        sources = {f"P{i}": text for i, (_, _, text) in enumerate(pages, start=1)}
        where = {f"P{i}": (doc, page) for i, (doc, page, _) in enumerate(pages, start=1)}
        block = "\n\n".join(f"[P{i}] {doc}, page {page + 1}\n{text.strip()}"
                            for i, (doc, page, text) in enumerate(pages, start=1))

        started = time.monotonic()
        prompt = ANSWER_PROMPT.format(sources=block, question=question)
        raw = self._call(trace, "answer", prompt)
        parsed = parse_json(raw)
        check = check_answer(parsed, sources)
        attempts = [check["tier"]]
        if check["tier"] in {"needs_check", "unverified", "not_found"}:
            yield {"type": "rechecking", "reason": check["reason"]}
            template = REASK_NOT_FOUND if check["tier"] == "not_found" else REASK_FAILED
            raw = self._call(trace, "re-answer", template.format(prompt=prompt, previous=raw[:4000],
                                                                problems=problems_of(check)))
            parsed = parse_json(raw)
            check = check_answer(parsed, sources)
            attempts.append(check["tier"])
        trace.step("answer", time.monotonic() - started, attempts=attempts)

        label = label_of(check)
        citations = []
        for f in check["figures"]:
            doc_page = where.get(str(f.get("source", "")).strip("[] ").upper())
            citations.append({
                "source": f.get("source"), "value": f.get("value"), "unit": f.get("unit"), "quote": f.get("quote"),
                "quote_found": f.get("quote_status") in {"exact", "row_match", "fuzzy"},
                "number_in_quote": f.get("number_status") in {"match", "n/a"},
                "doc_name": doc_page[0] if doc_page else None,
                "page": doc_page[1] + 1 if doc_page else None,  # 1-based, as a PDF viewer counts
            })
        result = {
            "question": question, "scope": scope, "filings": docs,
            "answer": str((parsed or {}).get("answer") or "The model's answer could not be read."),
            "answer_kind": (parsed or {}).get("answer_kind"),
            "label": label, "label_text": LABEL_TEXT[label], "check": check["reason"],
            "citations": citations,
            "calculation": {**((parsed or {}).get("calculation") or {}), "status": check.get("calc")}
            if (parsed or {}).get("calculation") else None,
        }
        trace.details = {"kept": kept, "pages": [[d, p + 1] for d, p, _ in pages], "attempts": attempts,
                         "top": [{"doc_name": c["doc_name"], "page": c["page_start"] + 1, "score": c["score"]} for c in top[:20]]}
        result["trace"] = trace.summary(PRICE_IN, PRICE_OUT)
        if self.traces:
            self.traces.save({**trace.to_dict(PRICE_IN, PRICE_OUT), "caller": caller, "label": label,
                              "answer": result["answer"]})
        if self.cache:
            self.cache.put(cache_key, result)
        yield {"type": "answer", **result, "cached": False}

    def answer(self, question: str, company: str | None = None, year: int | None = None,
               allowed: frozenset[str] | None = None, caller: str | None = None) -> dict:
        final = None
        for event in self.run(question, company, year, allowed, caller):
            final = event
        return final
