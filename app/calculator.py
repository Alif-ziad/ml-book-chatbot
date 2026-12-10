"""A small, safe calculator. The language model writes the arithmetic; Python does it.

Only numbers, + - * / ** %, brackets and a few one-argument functions are allowed. Nothing else
(no names, attributes, other functions or several arguments) can run, so a model output such as
"__import__('os')" is rejected instead of executed.

All arithmetic is done in floats. A very large number therefore fails at once with "too large",
instead of growing into a whole number with millions of digits: "(((10**100)**100)**100)**100" in
whole numbers would keep the server busy for minutes and then need gigabytes of memory.

Every failure (bad syntax, division by zero, sqrt of a negative number, log of zero, overflow,
a result that is not a finite real number) raises CalcError, so the caller can report it.
"""
from __future__ import annotations

import ast
import math
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# one-argument functions only; round/min/max were removed because "round(1.234,2)" needs a comma
_FUNCS = {"exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
          "sqrt": math.sqrt, "abs": abs}
_CONSTS = {"e": math.e, "pi": math.pi}
_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d,])")   # 10,000 or 1,250,000


class CalcError(ValueError):
    pass


def normalise(expr: str) -> str:
    """Accept the symbols people (and the book) use: × ÷ − ^, 10,000 and 5%."""
    expr = expr.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    expr = expr.replace("^", "**")
    expr = _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), expr)  # other commas stay and are rejected
    # a whole number before % is a percentage (25% -> (25/100)); "5 % 3" (a number after it) stays modulo
    expr = re.sub(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%(?!\s*[\d.(])", r"(\1/100)", expr)
    return expr.strip()


def evaluate(expr: str) -> float:
    expr = normalise(expr)
    if not expr or len(expr) > 300:
        raise CalcError("empty or too long expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError) as e:
        raise CalcError(f"not a valid expression: {expr}") from e
    try:
        value = _eval(tree.body)
    except CalcError:
        raise
    except ZeroDivisionError as e:
        raise CalcError("division by zero") from e
    except OverflowError as e:
        raise CalcError("the number is too large") from e
    except (ValueError, TypeError, ArithmeticError) as e:  # sqrt(-1), log(0), ...
        raise CalcError(f"not defined for these numbers ({e})") from e
    if isinstance(value, complex) or not isinstance(value, (int, float)):
        raise CalcError("the result is not a real number")
    if not math.isfinite(value):
        raise CalcError("the result is not a finite number")
    return float(value)


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        value = float(node.value)            # floats only (see the top of this file)
        if not math.isfinite(value):
            raise CalcError("a number in the expression is too large")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError("exponent too large")
        value = _BIN[type(node.op)](left, right)
        if isinstance(value, complex):
            raise CalcError("the result is not a real number")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords or len(node.args) != 1:
            raise CalcError(f"{node.func.id}() takes exactly one number")
        return _FUNCS[node.func.id](_eval(node.args[0]))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Name):
        raise CalcError(f"names such as '{node.id}' are not allowed; write the numbers themselves")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        raise CalcError(f"{node.func.id}() is not available; use only exp, log, sqrt and abs "
                        "(results are rounded automatically)")
    raise CalcError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


def fmt(x: float) -> str:
    """179.5 -> '179.5', 0.666666 -> '0.6667', 220.0 -> '220', 179500 -> '179,500', 0.0000123 -> '0.0000123'.

    Four decimals, or four significant digits for numbers below 0.01, so a small result is never shown as 0."""
    if not math.isfinite(x):
        raise CalcError("the result is not a finite number")
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}" if abs(x) >= 10000 else str(int(round(x)))
    decimals = min(15, max(4, 3 - math.floor(math.log10(abs(x)))))
    return f"{x:.{decimals}f}".rstrip("0").rstrip(".")


def pretty(expr: str) -> str:
    """'40 + 2.1*70 - 1.5*5' -> '40 + 2.1 × 70 − 1.5 × 5' for showing the working."""
    s = normalise(expr).replace("**", "^")
    s = re.sub(r"\s*\*\s*", " × ", s)
    s = re.sub(r"(?<=[\d)])\s*-\s*", " − ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s*\+\s*", " + ", s)
    return re.sub(r"\s+", " ", s).strip()
