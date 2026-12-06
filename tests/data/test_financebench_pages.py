"""Our page numbering matches FinanceBench's zero-indexed evidence_page_num.

Runs the real PDF loader on three known rows (one per question_type) and checks
that page ``evidence_page_num`` is the page containing the evidence text, and
that its neighbours are not (so an off-by-one would fail).

Token containment is used rather than an exact substring: parsers differ in
spacing and ligatures ("Flow s" vs "Flows"), which would make an exact match
test the parser instead of the page numbering.
"""

import re
from collections import Counter
from functools import lru_cache

import pytest

from eval.financebench import FINANCEBENCH_DIR, load_questions
from ingestion.loaders.pdf_loader import parse_pdf_pages

KNOWN_ROWS = {
    "financebench_id_06655": "metrics-generated, AMAZON_2017_10K, evidence on pages 37 and 39",
    "financebench_id_00685": "domain-relevant, BESTBUY_2023_10K, evidence on page 39",
    "financebench_id_01928": "novel-generated, AMCOR_2023Q4_EARNINGS, evidence on page 11",
}
PARSERS = [("pypdf", "inline"), ("pdfplumber", "inline")]

pytestmark = pytest.mark.skipif(
    not (FINANCEBENCH_DIR / "pdfs").exists(), reason="FinanceBench clone not present"
)


def _tokens(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.casefold()))


def containment(evidence: str, page: str) -> float:
    wanted, have = _tokens(evidence), _tokens(page)
    total = sum(wanted.values())
    return sum(min(count, have[token]) for token, count in wanted.items()) / total if total else 0.0


@lru_cache(maxsize=None)
def _pages(doc_name: str, parser: str, tables: str) -> tuple[str, ...]:
    parsed = parse_pdf_pages(FINANCEBENCH_DIR / "pdfs" / f"{doc_name}.pdf", parser=parser, tables=tables)
    assert not parsed.fallback_used
    return tuple(parsed.pages)


@pytest.mark.parametrize(("parser", "tables"), PARSERS)
@pytest.mark.parametrize("question_id", sorted(KNOWN_ROWS))
def test_evidence_page_num_is_zero_indexed_page_of_our_parse(question_id: str, parser: str, tables: str) -> None:
    question = next(q for q in load_questions() if q.id == question_id)
    for evidence in question.evidence:
        pages = _pages(evidence.doc_name, parser, tables)
        page = evidence.page_num
        scores = [containment(evidence.text, text) for text in pages]

        assert scores[page] >= 0.9, f"page {page} holds only {scores[page]:.2f} of the evidence"
        assert max(range(len(pages)), key=scores.__getitem__) == page
        for neighbour in (page - 1, page + 1):
            if 0 <= neighbour < len(pages):
                assert scores[neighbour] < scores[page] - 0.2, f"neighbour page {neighbour} also matches"
