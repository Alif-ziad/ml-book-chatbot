"""A small, safe calculator. The language model writes the arithmetic; Python does it.

Only numbers, + - * / ** %, brackets and a few named functions are allowed. Nothing else
(no names, attributes or calls to other functions) can run, so a model output such as
"__import__('os')" is rejected instead of executed.
"""
from __future__ import annotations

import ast
import math
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
          "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"e": math.e, "pi": math.pi}


class CalcError(ValueError):
    pass


def normalise(expr: str) -> str:
    """Accept the symbols people (and the book) use: × ÷ − ^ and 'e^(x)'."""
    expr = expr.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    expr = expr.replace("^", "**").replace(",", "")
    expr = re.sub(r"(\d)\s*%", r"(\1/100)", expr)
    return expr.strip()


def evaluate(expr: str) -> float:
    expr = normalise(expr)
    if not expr or len(expr) > 300:
        raise CalcError("empty or too long expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"not a valid expression: {expr}") from e
    return float(_eval(tree.body))


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError("exponent too large")
        try:
            return _BIN[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise CalcError("division by zero") from e
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise CalcError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


def fmt(x: float) -> str:
    """179.5 -> '179.5', 0.666666 -> '0.6667', 220.0 -> '220'."""
    if math.isfinite(x) and abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}".replace(",", " ") if abs(x) >= 10000 else str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def pretty(expr: str) -> str:
    """'40 + 2.1*70 - 1.5*5' -> '40 + 2.1 × 70 − 1.5 × 5' for showing the working."""
    s = normalise(expr).replace("**", "^")
    s = re.sub(r"\s*\*\s*", " × ", s)
    s = re.sub(r"(?<=[\d)])\s*-\s*", " − ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s*\+\s*", " + ", s)
    return re.sub(r"\s+", " ", s).strip()
