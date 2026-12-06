from eval.financebench import Evidence, is_relevant, lcs_ratio, normalize_text

EVIDENCE = Evidence(
    doc_name="3M_2018_10K",
    page_num=59,
    text="Purchases of property, plant and equipment (PP&E)\n  (1,577)  (1,373)",
)


def _rel(**kwargs) -> bool:
    defaults = {"doc_name": "3M_2018_10K", "page_start": 10, "page_end": 10, "chunk_text": "unrelated"}
    return is_relevant([EVIDENCE], **{**defaults, **kwargs})[0]


def test_normalize_collapses_whitespace_and_case() -> None:
    assert normalize_text("  Net   INCOME\n\n 5,363 ") == "net income 5,363"


def test_page_span_containing_evidence_page_is_relevant() -> None:
    assert _rel(page_start=59, page_end=59)
    assert _rel(page_start=58, page_end=60)


def test_page_span_boundaries_are_inclusive_and_exact() -> None:
    assert _rel(page_start=59, page_end=61)
    assert not _rel(page_start=60, page_end=61)
    assert not _rel(page_start=57, page_end=58)


def test_wrong_document_is_never_relevant_even_with_matching_page_and_text() -> None:
    assert not _rel(doc_name="3M_2017_10K", page_start=59, page_end=59, chunk_text=EVIDENCE.text)


def test_text_overlap_above_threshold_is_relevant_off_page() -> None:
    chunk = "cash flows ... PURCHASES of property,  plant and equipment (PP&E) (1,577) (1,373) more"
    assert _rel(chunk_text=chunk)


def test_text_overlap_below_threshold_is_not_relevant() -> None:
    assert not _rel(chunk_text="Purchases of property, plant")


def test_lcs_ratio_bounds() -> None:
    assert lcs_ratio("abc def", "xx ABC   DEF yy") == 1.0
    assert lcs_ratio("abcdefghij", "abcde") == 0.5
    assert lcs_ratio("", "anything") == 0.0


def test_threshold_is_inclusive_at_sixty_percent() -> None:
    evidence = Evidence(doc_name="D", page_num=0, text="abcdefghij")
    # 'abcdef' is 6 of 10 chars -> exactly 0.6 -> relevant; 5 of 10 -> not
    assert lcs_ratio("abcdefghij", "zzabcdefzz") == 0.6
    assert is_relevant([evidence], doc_name="D", page_start=5, page_end=5, chunk_text="zzabcdefzz")[0]
    assert not is_relevant([evidence], doc_name="D", page_start=5, page_end=5, chunk_text="zzabcdezz")[0]


def test_one_flag_per_evidence_item() -> None:
    evidence = [
        Evidence(doc_name="D", page_num=3, text="alpha"),
        Evidence(doc_name="D", page_num=9, text="beta"),
        Evidence(doc_name="E", page_num=3, text="gamma"),
    ]
    flags = is_relevant(evidence, doc_name="D", page_start=2, page_end=4, chunk_text="nothing")
    assert flags == [True, False, False]
