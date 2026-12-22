"""FinanceBench (open-source 150) dataset access, split and ground truth.

Data lives in data/external/financebench (a gitignored clone of
https://github.com/patronus-ai/financebench, CC BY-NC 4.0).

Ground truth for retrieval never uses chunk ids (they change with chunking).
A chunk is relevant to an evidence item when it comes from the evidence
document AND either its page span contains ``evidence_page_num`` (zero-indexed)
or it contains >= 60% of the evidence text by longest-common-substring ratio.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from config.settings import DATA_DIR

FINANCEBENCH_DIR = DATA_DIR / "external" / "financebench"
QUESTIONS_FILE = "data/financebench_open_source.jsonl"
DOC_INFO_FILE = "data/financebench_document_information.jsonl"
PDF_DIR_NAME = "pdfs"

SPLIT_SEED = 13
DEV_PER_TYPE_FRACTION = 0.5
LCS_RELEVANCE_THRESHOLD = 0.6


@dataclass(frozen=True)
class Evidence:
    doc_name: str
    page_num: int  # zero-indexed
    text: str
    full_page_text: str = ""


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str
    question_type: str
    question_reasoning: str | None
    company: str
    doc_name: str
    justification: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class DocInfo:
    doc_name: str
    company: str
    doc_type: str
    year: int
    sector: str = ""


# ---------------------------------------------------------------- loading


def load_questions(root: Path = FINANCEBENCH_DIR) -> list[Question]:
    questions: list[Question] = []
    with (root / QUESTIONS_FILE).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            questions.append(
                Question(
                    id=row["financebench_id"],
                    question=row["question"],
                    answer=row["answer"],
                    question_type=row["question_type"],
                    question_reasoning=row.get("question_reasoning"),
                    company=row["company"],
                    doc_name=row["doc_name"],
                    justification=row.get("justification") or "",
                    evidence=tuple(
                        Evidence(
                            doc_name=item["doc_name"],
                            page_num=int(item["evidence_page_num"]),
                            text=item["evidence_text"],
                            full_page_text=item.get("evidence_text_full_page") or "",
                        )
                        for item in row["evidence"]
                    ),
                )
            )
    return questions


def list_pdfs(root: Path = FINANCEBENCH_DIR) -> list[Path]:
    return sorted((root / PDF_DIR_NAME).glob("*.pdf"))


def load_doc_info(root: Path = FINANCEBENCH_DIR) -> dict[str, DocInfo]:
    """Metadata for every PDF in pdfs/.

    document_information.jsonl misses a few PDFs; for those the company, year
    and type are parsed from the file name (e.g. FOOTLOCKER_2022_10Q).
    """
    info: dict[str, DocInfo] = {}
    with (root / DOC_INFO_FILE).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            info[row["doc_name"]] = DocInfo(
                doc_name=row["doc_name"],
                company=row["company"],
                doc_type=str(row["doc_type"]).lower(),
                year=int(row["doc_period"]),
                sector=row.get("gics_sector") or "",
            )

    prefix_to_company = {_name_prefix(name): item.company for name, item in info.items()}
    for pdf in list_pdfs(root):
        if pdf.stem not in info:
            info[pdf.stem] = parse_doc_name(pdf.stem, prefix_to_company)
    return info


_YEAR_TOKEN = re.compile(r"^(\d{4})(Q\d)?$")


def _name_prefix(doc_name: str) -> str:
    tokens = doc_name.split("_")
    for index, token in enumerate(tokens):
        if _YEAR_TOKEN.match(token):
            return "_".join(tokens[:index]).upper()
    return doc_name.upper()


def parse_doc_name(doc_name: str, prefix_to_company: dict[str, str] | None = None) -> DocInfo:
    tokens = doc_name.split("_")
    year_index = next(
        (index for index, token in enumerate(tokens) if _YEAR_TOKEN.match(token)),
        None,
    )
    if year_index is None:
        raise ValueError(f"Cannot find a year in document name '{doc_name}'")

    year = int(tokens[year_index][:4])
    kind = tokens[year_index + 1] if year_index + 1 < len(tokens) else "unknown"
    prefix = "_".join(tokens[:year_index]).upper()
    company = (prefix_to_company or {}).get(prefix, prefix.replace("_", " ").title())
    return DocInfo(doc_name=doc_name, company=company, doc_type=kind.lower(), year=year)


def financebench_commit(root: Path = FINANCEBENCH_DIR) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- split


def stratified_split(
    questions: list[Question],
    *,
    seed: int = SPLIT_SEED,
    dev_fraction: float = DEV_PER_TYPE_FRACTION,
) -> dict[str, list[str]]:
    """Split ids into dev/test, stratified by question_type, deterministic per seed."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for question in questions:
        by_type[question.question_type].append(question.id)

    rng = random.Random(seed)
    split: dict[str, list[str]] = {"dev": [], "test": []}
    for question_type in sorted(by_type):
        ids = sorted(by_type[question_type])
        rng.shuffle(ids)
        cut = round(len(ids) * dev_fraction)
        split["dev"].extend(ids[:cut])
        split["test"].extend(ids[cut:])
    return {name: sorted(ids) for name, ids in split.items()}


def questions_for_split(
    split_name: str,
    questions: list[Question],
    *,
    seed: int = SPLIT_SEED,
) -> list[Question]:
    if split_name == "all":
        return list(questions)
    ids = set(stratified_split(questions, seed=seed)[split_name])
    return [question for question in questions if question.id in ids]


# ---------------------------------------------------------------- relevance


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def lcs_ratio(evidence_text: str, chunk_text: str) -> float:
    """Longest common substring length / normalised evidence length."""
    needle = normalize_text(evidence_text)
    haystack = normalize_text(chunk_text)
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
    match = matcher.find_longest_match(0, len(needle), 0, len(haystack))
    return match.size / len(needle)


def evidence_matches_chunk(
    evidence: Evidence,
    *,
    doc_name: str,
    page_start: int,
    page_end: int,
    chunk_text: str,
    threshold: float = LCS_RELEVANCE_THRESHOLD,
) -> bool:
    if doc_name != evidence.doc_name:
        return False
    if page_start <= evidence.page_num <= page_end:
        return True
    return lcs_ratio(evidence.text, chunk_text) >= threshold


def is_relevant(
    evidence: tuple[Evidence, ...] | list[Evidence],
    *,
    doc_name: str,
    page_start: int,
    page_end: int,
    chunk_text: str,
    threshold: float = LCS_RELEVANCE_THRESHOLD,
) -> list[bool]:
    """Relevance of one chunk against each evidence item (same order as ``evidence``)."""
    return [
        evidence_matches_chunk(
            item,
            doc_name=doc_name,
            page_start=page_start,
            page_end=page_end,
            chunk_text=chunk_text,
            threshold=threshold,
        )
        for item in evidence
    ]


# ---------------------------------------------------------------- scope


_YEAR_PATTERN = re.compile(r"(?<!\d)(?:FY\s?'?)?(20\d{2}|19\d{2})(?!\d)", re.IGNORECASE)
_SHORT_FY_PATTERN = re.compile(r"\bFY\s?'?(\d{2})\b", re.IGNORECASE)
_Q_YEAR_PATTERN = re.compile(r"\bQ[1-4]\s?'(\d{2})\b", re.IGNORECASE)

COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "Johnson & Johnson": ("johnson & johnson", "jnj", "j&j", "johnson and johnson"),
    "PG&E Corporation": ("pg&e",),
    "AES Corporation": ("aes",),
    "Coca-Cola": ("coca-cola", "coca cola", "coke"),
    "McDonalds": ("mcdonald's", "mcdonalds", "mcdonald"),
    "MGM Resorts": ("mgm",),
    "Paypal": ("paypal",),
    "eBay": ("ebay",),
    "JPMorgan": ("jpmorgan", "jp morgan", "jpm"),
    "Kraft Heinz": ("kraft heinz", "kraft"),
    "Foot Locker": ("foot locker", "footlocker"),
    "Ulta Beauty": ("ulta",),
    "Best Buy": ("best buy",),
    "American Express": ("american express", "amex"),
    "American Water Works": ("american water works", "american water"),
    "Lockheed Martin": ("lockheed",),
    "General Mills": ("general mills",),
    "Activision Blizzard": ("activision",),
}


def extract_scope(question: str, companies: list[str]) -> dict[str, str | int]:
    """Company + fiscal year mentioned in the question text.

    A rule-based stand-in for a query parser: it does NOT look at the gold
    document. Returns {} when nothing is found; only the found keys otherwise.
    """
    lowered = question.casefold()
    scope: dict[str, str | int] = {}

    best: tuple[int, str] | None = None
    for company in companies:
        names = COMPANY_ALIASES.get(company, ()) + (company.casefold(),)
        for name in names:
            match = re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", lowered)
            if match and (best is None or len(name) > best[0]):
                best = (len(name), company)
    if best is not None:
        scope["company"] = best[1]

    years = [int(value) for value in _YEAR_PATTERN.findall(question)]
    years += [2000 + int(value) for value in _SHORT_FY_PATTERN.findall(question)]
    years += [2000 + int(value) for value in _Q_YEAR_PATTERN.findall(question)]
    if years:
        scope["year"] = max(years)
    return scope


def resolve_scope(scope: dict[str, str | int], docs: list[DocInfo]) -> dict[str, str | int]:
    """Fall back when no filing matches the company and year asked about.

    A question about a year's forecast or outlook (e.g. "FY2023 production rates") is
    answered by the previous year's filing, which the collection may hold while having
    no filing dated that year. Then the latest earlier year of that company is used,
    or the company alone if it has no earlier filing.
    """
    company, year = scope.get("company"), scope.get("year")
    if company is None or year is None:
        return scope
    years = {info.year for info in docs if info.company == company}
    if not years or year in years:
        return scope
    earlier = [y for y in years if y < int(year)]
    if earlier:
        return {**scope, "year": max(earlier)}
    return {key: value for key, value in scope.items() if key != "year"}
