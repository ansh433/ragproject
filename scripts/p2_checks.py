"""Code checks on a cited answer, and the confidence tier they add up to.

The answer prompt asks for JSON:
  {"working": ..., "answer_kind": "figure|calculation|judgement|not_found",
   "answer": ..., "figures": [{"value", "unit", "source", "quote"}],
   "support": [{"source", "quote"}],
   "calculation": {"formula", "inputs": {"a": "figures[0]", ...}, "result"} | null}

Rules (stated in full in the experiment design):
  quote   the quote exists in its cited source: exact after normalising, else a
          sliding-window fuzzy match >= 0.92, else a table row holding the
          quote's label words and numbers on one line (four-digit years
          1990-2039 are left out there, as they sit in column headers); quotes under 15
          characters or made only of numbers are too short to count.
  number  a figure's value appears in its quote: compared as numbers, absolute
          values, allowing x1000 unit steps and rounding to the value's last
          shown decimal.
  calc    every input passes quote+number (an input written as a plain number must
          equal such a figure), the formula is plain arithmetic, and
          code's result matches the stated one within rounding or 1%.
  support statement quotes ("support": [{"source", "quote"}]) get the quote
          rule only; they let a judgement answer show its grounds.
  tier    verified / analysis / needs_check / unverified / not_found.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import unicodedata
from difflib import SequenceMatcher

FUZZY_BAR = 0.92
MIN_QUOTE_CHARS = 15
REL_TOLERANCE = 0.01
STRONG = {"exact", "row_match"}

_NUM = re.compile(r"\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?%?|\(?-?\$?\s?\.\d+\)?%?")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
                 ("–", "-"), ("—", "-"), ("−", "-"), (" ", " ")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_number(token: str) -> float | None:
    """'$1,577' -> 1577, '(1,577)' -> -1577, '5.1%' -> 5.1."""
    text = token.strip()
    negative = text.startswith("(") and text.endswith(")") or text.lstrip("($ ").startswith("-")
    digits = re.sub(r"[^\d.]", "", text)
    if not digits or digits == "." or digits.count(".") > 1:
        return None
    value = float(digits)
    return -value if negative else value


def numbers_in(text: str) -> list[float]:
    values = []
    for token in _NUM.findall(normalise(text)):
        value = parse_number(token)
        if value is not None:
            values.append(value)
    return values


def decimals_of(value: str) -> int:
    match = re.search(r"\.(\d+)", str(value))
    return len(match.group(1)) if match else 0


def value_matches(value: str, candidates: list[float]) -> bool:
    """Is the figure `value` one of `candidates`, up to sign, x1000 unit steps and rounding?"""
    target = parse_number(str(value))
    if target is None:
        return False
    target = abs(target)
    tolerance = 0.5 * 10 ** -decimals_of(value)
    for candidate in candidates:
        for scale in (1, 1e-3, 1e-6, 1e-9, 1e3, 1e6, 1e9):
            if abs(abs(candidate) * scale - target) <= tolerance + 1e-12:
                return True
    return False


def _label_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z&'-]{2,}", normalise(text))]


def _is_year(n: float, token: str) -> bool:
    return re.fullmatch(r"\d{4}", token.strip()) is not None and 1990 <= n <= 2039


def find_quote(quote: str, source: str) -> tuple[str, float]:
    """exact | fuzzy | row_match | missing | too_short, with a similarity score."""
    q = normalise(quote)
    if len(q) < MIN_QUOTE_CHARS or not re.search(r"[a-z]{3,}", q):
        return "too_short", 0.0
    s = normalise(source)
    if q in s:
        return "exact", 1.0
    best, step = 0.0, max(1, len(q) // 5)
    for start in range(0, max(1, len(s) - len(q) + 1), step):
        window = s[start:start + len(q)]
        matcher = SequenceMatcher(None, q, window, autojunk=False)
        if matcher.real_quick_ratio() < FUZZY_BAR or matcher.quick_ratio() < FUZZY_BAR:
            continue
        best = max(best, matcher.ratio())
        if best >= FUZZY_BAR:
            return "fuzzy", round(best, 3)
    # Table rows: the quote's words and numbers on one line of the source.
    words = _label_words(quote)
    nums = [parse_number(t) for t in _NUM.findall(normalise(quote)) if not _is_year(parse_number(t) or 0, t)]
    nums = [n for n in nums if n is not None]
    if words and nums:
        for line in str(source).splitlines():
            line_norm = normalise(line)
            present = sum(1 for w in words if w in line_norm)
            line_nums = numbers_in(line)
            if present >= max(1, math.ceil(0.8 * len(words))) and all(
                any(abs(abs(n) - abs(m)) < 1e-9 for m in line_nums) for n in nums
            ):
                return "row_match", 1.0
    return "missing", round(best, 3)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(formula: str, values: dict[str, float]) -> float:
    """Plain arithmetic only: input letters, numbers, + - * / and brackets. Nothing is executed."""
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        raise ValueError(f"not plain arithmetic: {ast.dump(node)[:80]}")
    return walk(ast.parse(str(formula).replace("×", "*").replace("÷", "/"), mode="eval"))


def check_figure(figure: dict, sources: dict[str, str]) -> dict:
    source_id = str(figure.get("source", "")).strip("[] ").upper()
    text = sources.get(source_id)
    if text is None:
        return {**figure, "quote_status": "unknown_source", "score": 0.0, "number_status": "n/a"}
    status, score = find_quote(str(figure.get("quote", "")), text)
    value = figure.get("value")
    if value in (None, ""):
        number_status = "n/a"
    elif status in {"missing", "too_short"}:
        number_status = "unchecked"
    else:
        number_status = "match" if value_matches(str(value), numbers_in(str(figure.get("quote", "")))) else "number_not_in_quote"
    return {**figure, "quote_status": status, "score": score, "number_status": number_status}


def check_calculation(calc: dict | None, figures: list[dict]) -> str:
    if not calc or not calc.get("formula"):
        return "no_formula"
    values: dict[str, float] = {}
    for name, ref in (calc.get("inputs") or {}).items():
        match = re.fullmatch(r"\s*figures\[(\d+)\]\s*", str(ref))
        if match and int(match.group(1)) < len(figures):
            figure = figures[int(match.group(1))]
        else:
            # An input written as a plain number counts if it equals a figure whose quote and number passed.
            same = [f for f in figures if f["quote_status"] in STRONG | {"fuzzy"} and f["number_status"] == "match"
                    and parse_number(str(f.get("value"))) is not None
                    and value_matches(str(ref), [parse_number(str(f.get("value")))])]
            if not same:
                return "input_unverified"
            figure = same[0]
        if figure["quote_status"] not in STRONG | {"fuzzy"} or figure["number_status"] != "match":
            return "input_unverified"
        number = parse_number(str(figure.get("value")))
        if number is None:
            return "input_unverified"
        values[str(name)] = number
    try:
        computed = safe_eval(str(calc["formula"]), values)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
        return "no_formula"
    stated = parse_number(str(calc.get("result", "")))
    if stated is None:
        return "no_formula"
    tolerance = max(0.5 * 10 ** -decimals_of(str(calc.get("result"))), REL_TOLERANCE * abs(computed))
    return "recomputed" if abs(abs(computed) - abs(stated)) <= tolerance else "math_mismatch"


def check_answer(parsed: dict | None, sources: dict[str, str]) -> dict:
    """All checks plus the tier. `sources` maps the ids shown in the prompt (C3, P59...) to text."""
    if not isinstance(parsed, dict):
        return {"tier": "unverified", "reason": "unparseable", "figures": [], "calc": None}
    kind = str(parsed.get("answer_kind", "")).lower().strip()
    if kind == "not_found":
        return {"tier": "not_found", "reason": "model abstained", "figures": [], "calc": None}
    figures = [check_figure(f, sources) for f in (parsed.get("figures") or []) if isinstance(f, dict)]
    support = [check_figure({"source": f.get("source"), "quote": f.get("quote"), "value": None}, sources)
               for f in (parsed.get("support") or []) if isinstance(f, dict)]
    real = [f for f in figures + support if f["quote_status"] in STRONG | {"fuzzy"}]
    if not real:
        return {"tier": "unverified", "reason": "no quote found in the sources", "figures": figures + support, "calc": None}
    calc = check_calculation(parsed.get("calculation"), figures) if (kind == "calculation" or parsed.get("calculation")) else None

    problems = []
    if any(f["quote_status"] not in STRONG for f in figures + support):
        problems.append("a quote is weak or missing")
    if any(f["number_status"] not in {"match", "n/a"} for f in figures):
        problems.append("a figure is not in its quote")
    if calc is not None and calc != "recomputed":
        problems.append(f"calculation: {calc}")
    if problems:
        return {"tier": "needs_check", "reason": "; ".join(problems), "figures": figures + support, "calc": calc}
    return {"tier": "analysis" if kind == "judgement" else "verified", "reason": "all checks passed",
            "figures": figures + support, "calc": calc}
