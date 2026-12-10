"""A small, safe calculator. The language model writes the arithmetic; Python does it.

Only numbers, + - * / ** %, brackets and a few one-argument functions are allowed. Nothing else
(no names, attributes, other functions or several arguments) can run, so a model output such as
"__import__('os')" is rejected instead of executed.

All arithmetic is done in floats. A very large number therefore fails at once with "too large",
instead of growing into a whole number with millions of digits: "(((10**100)**100)**100)**100" in
whole numbers would keep the server busy for minutes and then need gigabytes of memory.

Floats leave rounding noise when two nearly equal numbers are subtracted ("0.1 + 0.2 - 0.3" gives
0.0000000000000000555). Such a sum or difference, smaller than a millionth of a millionth of the
numbers it came from, is set to exactly 0. Every other small result is kept and shown as it is
("1/(1+exp(25))" is about 1.389e-11, not 0).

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
        if isinstance(node.op, (ast.Add, ast.Sub)) and abs(value) < 1e-12 * max(abs(left), abs(right)):
            value = 0.0                      # rounding noise of a cancellation (see the top of this file)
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
    """179.5 -> '179.5', 0.666666 -> '0.6667', 220.0 -> '220', 179500 -> '179,500', 0.0000123 -> '0.0000123',
    1.3887943864771144e-11 -> '1.389e-11', 0.0 -> '0'.

    Only an exact zero is shown as 0. Other numbers: a whole number when within 0.000000001 of one (and
    not 0), four decimals, four significant digits below 0.01, and below 0.000001 scientific notation."""
    if not math.isfinite(x):
        raise CalcError("the result is not a finite number")
    if x == 0:
        return "0"
    if round(x) != 0 and abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}" if abs(x) >= 10000 else str(int(round(x)))
    if abs(x) < 1e-6:
        return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{x:.4g}")   # 1.389e-11, not 1.389e-011
    decimals = max(4, 3 - math.floor(math.log10(abs(x))))
    return f"{x:.{decimals}f}".rstrip("0").rstrip(".")


def pretty(expr: str) -> str:
    """'40 + 2.1*70 - 1.5*5' -> '40 + 2.1 × 70 − 1.5 × 5' for showing the working."""
    s = normalise(expr).replace("**", "^")
    s = re.sub(r"\s*\*\s*", " × ", s)
    s = re.sub(r"(?<=[\d)])\s*-\s*", " − ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s*\+\s*", " + ", s)
    return re.sub(r"\s+", " ", s).strip()
