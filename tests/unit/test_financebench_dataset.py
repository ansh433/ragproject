from collections import Counter

import pytest

from eval.financebench import (
    FINANCEBENCH_DIR,
    Question,
    extract_scope,
    load_doc_info,
    load_questions,
    parse_doc_name,
    stratified_split,
)

COMPANIES = ["3M", "Johnson & Johnson", "Pfizer", "AMD", "Amazon", "Best Buy", "Coca-Cola", "PG&E Corporation"]


def _questions(per_type: int = 50) -> list[Question]:
    return [
        Question(id=f"{kind}-{i:03d}", question="q", answer="a", question_type=kind, question_reasoning=None,
                 company="c", doc_name="d", justification="", evidence=())
        for kind in ("metrics-generated", "domain-relevant", "novel-generated")
        for i in range(per_type)
    ]


def test_split_is_stratified_disjoint_and_complete() -> None:
    questions = _questions()
    split = stratified_split(questions)
    assert len(split["dev"]) == 75 and len(split["test"]) == 75
    assert not set(split["dev"]) & set(split["test"])
    by_type = Counter(q_id.split("-0")[0] for q_id in split["dev"])
    assert set(by_type.values()) == {25}


def test_split_is_deterministic_per_seed() -> None:
    questions = _questions()
    assert stratified_split(questions) == stratified_split(list(reversed(questions)))
    assert stratified_split(questions, seed=13) != stratified_split(questions, seed=14)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the FY2018 capital expenditure amount (in USD millions) for 3M?", {"company": "3M", "year": 2018}),
        ("Which business segment of JnJ will be treated as a discontinued operation from August 30, 2023 onward?", {"company": "Johnson & Johnson", "year": 2023}),
        ("As of Q2'2023, is Pfizer spinning off any large business segments?", {"company": "Pfizer", "year": 2023}),
        ("What drove AMD's revenue change in FY22 versus FY21?", {"company": "AMD", "year": 2022}),
        ("Is Coca-Cola a capital intensive business?", {"company": "Coca-Cola"}),
        ("What is the gross margin of an unnamed company?", {}),
    ],
)
def test_extract_scope(question: str, expected: dict) -> None:
    assert extract_scope(question, COMPANIES) == expected


def test_extract_scope_prefers_longest_company_name() -> None:
    assert extract_scope("PG&E Corporation FY2020", COMPANIES + ["PG"])["company"] == "PG&E Corporation"


def test_parse_doc_name() -> None:
    info = parse_doc_name("FOOTLOCKER_2022_10Q", {"FOOTLOCKER": "Foot Locker"})
    assert (info.company, info.year, info.doc_type) == ("Foot Locker", 2022, "10q")
    info = parse_doc_name("ADOBE_2022Q2_10Q", {})
    assert (info.company, info.year, info.doc_type) == ("Adobe", 2022, "10q")


requires_data = pytest.mark.skipif(
    not (FINANCEBENCH_DIR / "data").exists(), reason="FinanceBench clone not present"
)


@requires_data
def test_real_dataset_shape_and_split() -> None:
    questions = load_questions()
    assert len(questions) == 150
    split = stratified_split(questions)
    dev_types = Counter(q.question_type for q in questions if q.id in set(split["dev"]))
    assert dev_types == {"metrics-generated": 25, "domain-relevant": 25, "novel-generated": 25}


@requires_data
def test_every_pdf_has_metadata_and_every_evidence_doc_exists() -> None:
    info = load_doc_info()
    pdfs = {path.stem for path in (FINANCEBENCH_DIR / "pdfs").glob("*.pdf")}
    assert pdfs <= set(info)
    assert {e.doc_name for q in load_questions() for e in q.evidence} <= pdfs


def test_resolve_scope_falls_back_to_latest_earlier_year():
    from eval.financebench import DocInfo, resolve_scope
    docs = [DocInfo("BOEING_2022_10K", "Boeing", "10k", 2022), DocInfo("BOEING_2018_10K", "Boeing", "10k", 2018),
            DocInfo("3M_2023Q2_10Q", "3M", "10q", 2023)]
    assert resolve_scope({"company": "Boeing", "year": 2023}, docs) == {"company": "Boeing", "year": 2022}
    assert resolve_scope({"company": "Boeing", "year": 2022}, docs) == {"company": "Boeing", "year": 2022}
    assert resolve_scope({"company": "Boeing", "year": 2010}, docs) == {"company": "Boeing"}
    assert resolve_scope({"company": "3M"}, docs) == {"company": "3M"}
