"""A small, safe calculator. The language model writes the arithmetic; Python does it.

Only numbers, + - * / ** %, brackets and a few one-argument functions are allowed. Nothing else
(no names, attributes, other functions or several arguments) can run, so a model output such as
"__import__('os')" is rejected instead of executed.

The arithmetic is done in decimal with 50 significant digits (Python's decimal module), and every
number is used exactly as it is written: its digits are taken from the expression text, because
Python's parser has already rounded each decimal number to the nearest binary float
("0.10000000000000001" would become 0.1). So "0.1 + 0.2 - 0.3" is exactly 0,
"1099511627776.0001 - 1099511627776" is exactly 0.0001, and no result is changed afterwards.
Sums, differences and products of the numbers written are exact up to 50 significant digits; a
division, root, power or exp/log that does not come out exactly, and a number written with more
than 50 significant digits, is rounded at the 50th digit (so "1/3*3 - 1" gives -1e-50, not 0).
The result is converted to a float only at the end, for display.

Numbers are limited to the range of a float (about 1e308), and an exponent to 100, so a very large
number fails at once with "too large" instead of growing for minutes:
"(((10**100)**100)**100)**100" stops at the second power.

Every failure (bad syntax, division by zero, sqrt of a negative number, log of zero, overflow,
a result that is not a finite real number) raises CalcError, so the caller can report it.
"""
from __future__ import annotations

import ast
import decimal
import math
import operator
import re
from decimal import Decimal

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# one-argument functions only; round/min/max were removed because "round(1.234,2)" needs a comma
_FUNCS = {"exp": Decimal.exp, "log": Decimal.ln, "ln": Decimal.ln, "log10": Decimal.log10,
          "log2": lambda x: x.ln() / Decimal(2).ln(), "sqrt": Decimal.sqrt, "abs": abs}
_PI = Decimal("3.14159265358979323846264338327950288419716939937510")
_CONSTS = {"e": lambda: Decimal(1).exp(), "pi": lambda: +_PI}
# 50 significant digits; past about 1e308 (a float's limit) a number is too large
_CONTEXT = decimal.Context(prec=50, Emax=308, Emin=-999,
                           traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow])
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
    for node in ast.walk(tree):              # keep each decimal number's digits as they are written
        if isinstance(node, ast.Constant) and type(node.value) is float:
            node.text = ast.get_source_segment(expr, node)
    try:
        with decimal.localcontext(_CONTEXT):
            value = _eval(tree.body)
    except CalcError:
        raise
    except ZeroDivisionError as e:          # also decimal's DivisionByZero and 0/0
        raise CalcError("division by zero") from e
    except (decimal.Overflow, OverflowError) as e:
        raise CalcError("the number is too large") from e
    except (ValueError, TypeError, ArithmeticError) as e:  # sqrt(-1), log(-1), ...
        raise CalcError(f"not defined for these numbers ({type(e).__name__})") from e
    result = float(value)                    # only here, for display
    if not value.is_finite() or not math.isfinite(result):
        raise CalcError("the result is not a finite number")
    return result


def _eval(node) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):   # not True/False
        if type(node.value) is int:
            value = Decimal(node.value)      # exact
        else:                                # the written digits, not the float the parser made of them
            value = Decimal((getattr(node, "text", None) or repr(node.value)).replace("_", ""))
        if not value.is_finite() or (value and value.adjusted() > _CONTEXT.Emax):
            raise CalcError("a number in the expression is too large")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in (*_BIN, ast.Pow, ast.Mod):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            return _power(left, right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise CalcError("division by zero")
        if isinstance(node.op, ast.Mod):    # Python's rule: the sign of the divisor ("-7 % 3" is 2)
            value = left % right
            return value + right if value and (value < 0) != (right < 0) else value
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords or len(node.args) != 1:
            raise CalcError(f"{node.func.id}() takes exactly one number")
        value = _FUNCS[node.func.id](_eval(node.args[0]))
        if not value.is_finite():           # log(0) is -Infinity in decimal
            raise CalcError(f"{node.func.id}() is not defined for this number")
        return value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]()
    if isinstance(node, ast.Name):
        raise CalcError(f"names such as '{node.id}' are not allowed; write the numbers themselves")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        raise CalcError(f"{node.func.id}() is not available; use only exp, log, sqrt and abs "
                        "(results are rounded automatically)")
    raise CalcError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


def _power(base: Decimal, exponent: Decimal) -> Decimal:
    if abs(exponent) > 100:
        raise CalcError("exponent too large")
    if exponent == 0:
        return Decimal(1)                    # decimal leaves 0**0 undefined; Python gives 1
    if base == 0 and exponent < 0:
        raise CalcError("division by zero")
    if base < 0 and exponent != exponent.to_integral_value():
        raise CalcError("the result is not a real number")
    return base ** exponent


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
