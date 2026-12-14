"""Dice in an answer or a draft: real rolls, made by this code and never by the model.

A model asked to roll invented its results (QA of 2026-12-13). It now writes `[[roll:<formula>]]` where a result
belongs, and `models.output.CitationMarkers` puts `rolled(formula)` there while the text streams. The model never sees
a result, so it can state none, and a roll costs no further call.

The rules are the application's dice roller's: the frontend's `src/dice.ts` is their one definition, the backend's
`DiceFormula` copies them, and so does this module (the same matrix of formulas tests the three). A formula is a sum of
terms joined by `+` or `-`, each a product of factors joined by `*`; a factor is a dice group `[N]dS` or a whole number
without leading zeros; white space only at either end and around a sign. S runs from 2 to 1000, N from 1 to 100 with at
most 100 dice in all, a number from 0 to 1000, the largest total to `MAX_TOTAL`, and at least one dice group is needed.
Each die comes from the system's secure random source, with no bias.
"""

from __future__ import annotations

import math
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass

MIN_SIDES = 2
MAX_SIDES = 1000
MAX_DICE = 100
MAX_NUMBER = 1000
MAX_TOTAL = 1_000_000_000

# JavaScript's `\s`, which the frontend's rules are written with: Python's differs (U+0085 and U+FEFF among others).
_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_AROUND_SIGN = re.compile(rf"[{_SPACE}]*([+*-])[{_SPACE}]*")
_ENDS = re.compile(rf"^[{_SPACE}]+|[{_SPACE}]+$")
_FACTOR = re.compile(r"(?:([1-9][0-9]{0,2})?d([1-9][0-9]{0,3})|(0|[1-9][0-9]{0,3}))", re.ASCII)

# A whole number from 0 up to, not including, its argument.
type Draw = Callable[[int], int]


@dataclass(frozen=True)
class Factor:
    """A dice group (`count` dice of `sides`), or a number (`sides` 0, `count` its value)."""

    count: int
    sides: int = 0

    @property
    def most(self) -> int:
        return self.count * self.sides if self.sides else self.count

    @property
    def text(self) -> str:
        return f"{self.count}d{self.sides}" if self.sides else str(self.count)


@dataclass(frozen=True)
class Term:
    """Factors multiplied together, added (`sign` 1) or taken away (-1)."""

    sign: int
    factors: tuple[Factor, ...]


def _factor(text: str) -> Factor | None:
    read = _FACTOR.fullmatch(text)
    if read is None:
        return None
    count, sides, number = read.groups()
    if number is not None:
        return Factor(int(number)) if int(number) <= MAX_NUMBER else None
    group = Factor(int(count or 1), int(sides))
    return group if group.count <= MAX_DICE and MIN_SIDES <= group.sides <= MAX_SIDES else None


def parse(text: str) -> tuple[Term, ...] | None:
    """The terms of a formula, or None when the dice roller would not read it."""
    joined = _AROUND_SIGN.sub(r"\1", _ENDS.sub("", text)).replace("D", "d")
    # The signs between the terms, kept as pieces of their own: term, sign, term, sign, ...
    pieces = ["+", *re.split(r"([+-])", joined)]
    terms: list[Term] = []
    for sign, body in zip(pieces[::2], pieces[1::2], strict=True):
        factors = [_factor(one) for one in body.split("*")]
        known = tuple(one for one in factors if one is not None)
        if len(known) != len(factors):
            return None
        terms.append(Term(-1 if sign == "-" else 1, known))
    dice = sum(one.count for term in terms for one in term.factors if one.sides)
    most = sum(math.prod(one.most for one in term.factors) for term in terms)
    return tuple(terms) if 1 <= dice <= MAX_DICE and most <= MAX_TOTAL else None


def normalised(terms: tuple[Term, ...]) -> str:
    """The formula with no white space and every count written, as the dice roller shows it."""
    signed = "".join(("-" if term.sign < 0 else "+") + "*".join(one.text for one in term.factors) for term in terms)
    return signed.removeprefix("+")


def rolled(text: str, draw: Draw = secrets.randbelow) -> str:
    """The roll of a formula as the GM reads it, in no language: the formula, each die and the total, "2d6+3 (4, 5) =
    12"; each group named when there are several, "1d8+2d6 (1d8: 5 · 2d6: 3, 4) = 12"; "1d20 = 13" for one die alone.
    A text that is no formula comes back as it is: nothing is rolled for it."""
    terms = parse(text)
    if terms is None:
        return text
    groups: list[tuple[str, list[int]]] = []
    total = 0
    for term in terms:
        product = term.sign
        for one in term.factors:
            if not one.sides:
                product *= one.count
                continue
            results = [draw(one.sides) + 1 for _ in range(one.count)]
            groups.append((one.text, results))
            product *= sum(results)
        total += product
    formula = normalised(terms)
    if len(groups) == 1:
        name, results = groups[0]
        shown = ", ".join(map(str, results))
        return f"{formula} = {total}" if formula == name and len(results) == 1 else f"{formula} ({shown}) = {total}"
    shown = " · ".join(f"{name}: {', '.join(map(str, results))}" for name, results in groups)
    return f"{formula} ({shown}) = {total}"
