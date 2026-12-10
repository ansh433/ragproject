import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from p2_checks import check_answer, find_quote, safe_eval, value_matches  # noqa: E402

PAGE = """3M Company and Subsidiaries Consolidated Statement of Cash Flows
(Millions) 2018 2017 2016
Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420)
Net sales $ 32,765 $ 31,657 $ 29,925
Capital expenditures totaled $1,577 million during 2018, compared with $1,373 million in 2017."""
SOURCES = {"P59": PAGE}


def fig(value, quote, source="P59"):
    return {"value": value, "unit": "USD millions", "source": source, "quote": quote}


def test_quote_exact_fuzzy_row_and_short():
    assert find_quote("Capital expenditures totaled $1,577 million", PAGE)[0] == "exact"
    assert find_quote("Capital  expenditures total-ed $1,577 million", PAGE)[0] == "fuzzy"
    assert find_quote("Purchases of property, plant and equipment (1,577)", PAGE)[0] == "row_match"
    assert find_quote("(1,577)", PAGE)[0] == "too_short"
    assert find_quote("Capital spending reached $1,512 million", PAGE)[0] == "missing"


def test_value_matching_units_sign_rounding():
    assert value_matches("1,577", [-1577.0])          # parentheses = negative in accounts
    assert value_matches("1.6", [1577.0])             # $1.6B vs 1,577 (millions)
    assert not value_matches("1.58", [1523.0])        # rounding only to the shown decimal
    assert value_matches("5.1%", [5.1])
    assert not value_matches("1,512", [1577.0])


def test_safe_eval_rejects_code():
    assert safe_eval("a / b * 100", {"a": 1577, "b": 32765}) == 1577 / 32765 * 100
    for bad in ("__import__('os')", "a ** 2", "open('x')"):
        try:
            safe_eval(bad, {"a": 1})
        except ValueError:
            continue
        raise AssertionError(bad)


def test_tiers():
    lookup = {"answer_kind": "figure", "answer": "$1,577 million",
              "figures": [fig("1,577", "Capital expenditures totaled $1,577 million")]}
    assert check_answer(lookup, SOURCES)["tier"] == "verified"

    wrong_number = {**lookup, "figures": [fig("1,512", "Capital expenditures totaled $1,577 million")]}
    assert check_answer(wrong_number, SOURCES)["tier"] == "needs_check"

    invented = {**lookup, "figures": [fig("1,512", "Capital spending reached $1,512 million")]}
    assert check_answer(invented, SOURCES)["tier"] == "unverified"

    unknown_source = {**lookup, "figures": [fig("1,577", "Capital expenditures totaled $1,577 million", "P12")]}
    assert check_answer(unknown_source, SOURCES)["tier"] == "unverified"

    ratio = {"answer_kind": "calculation", "answer": "4.8%",
             "figures": [fig("1,577", "Capital expenditures totaled $1,577 million"),
                         fig("32,765", "Net sales $ 32,765 $ 31,657 $ 29,925")],
             "calculation": {"formula": "a / b * 100", "inputs": {"a": "figures[0]", "b": "figures[1]"}, "result": "4.8%"}}
    out = check_answer(ratio, SOURCES)
    assert out["calc"] == "recomputed" and out["tier"] == "verified"

    bad_math = {**ratio, "calculation": {**ratio["calculation"], "result": "6.2%"}}
    assert check_answer(bad_math, SOURCES)["calc"] == "math_mismatch"

    no_formula = {**ratio, "calculation": None}
    assert check_answer(no_formula, SOURCES)["tier"] == "needs_check"

    judgement = {"answer_kind": "judgement", "answer": "Not capital-intensive",
                 "figures": [fig("1,577", "Capital expenditures totaled $1,577 million")]}
    assert check_answer(judgement, SOURCES)["tier"] == "analysis"

    assert check_answer({"answer_kind": "not_found", "answer": "NOT_FOUND"}, SOURCES)["tier"] == "not_found"
    assert check_answer(None, SOURCES)["tier"] == "unverified"


def test_row_match_ignores_header_years():
    from p2_checks import find_quote
    source = "Segment results 2022 2021\nConsumer & Community Banking Net income/(loss) 3,100 4,800\n"
    assert find_quote("Consumer & Community Banking Net income/(loss) 2022: 3,100", source)[0] == "row_match"
    assert find_quote("Consumer & Community Banking Net income/(loss) 2022: 3,900", source)[0] == "missing"


def test_judgement_with_support_quote_is_analysis():
    from p2_checks import check_answer
    sources = {"P1": "Our business depends on commercial airlines, which have historically been cyclical."}
    base = {"answer_kind": "judgement", "answer": "Yes, cyclical.", "figures": [], "calculation": None}
    good = {**base, "support": [{"source": "P1", "quote": "commercial airlines, which have historically been cyclical"}]}
    bad = {**base, "support": [{"source": "P1", "quote": "airline demand has never been cyclical at all"}]}
    assert check_answer(good, sources)["tier"] == "analysis"
    assert check_answer(bad, sources)["tier"] == "unverified"
    assert check_answer(base, sources)["tier"] == "unverified"


def test_calculation_inputs_written_as_plain_numbers():
    from p2_checks import check_answer
    sources = {"P1": "Total current assets 6,098\nTotal current liabilities 17,606\n"}
    figs = [{"value": "6,098", "source": "P1", "quote": "Total current assets 6,098"},
            {"value": "17,606", "source": "P1", "quote": "Total current liabilities 17,606"}]
    base = {"answer_kind": "calculation", "answer": "0.35", "figures": figs}
    ok = {**base, "calculation": {"formula": "a / b", "inputs": {"a": "6098", "b": "17,606"}, "result": "0.35"}}
    bad = {**base, "calculation": {"formula": "a / b", "inputs": {"a": "6100", "b": "17,606"}, "result": "0.35"}}
    assert check_answer(ok, sources)["tier"] == "verified"
    assert check_answer(bad, sources)["calc"] == "input_unverified"
