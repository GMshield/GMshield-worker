"""Dice in an answer or a draft: real rolls, made by this code and never by the model.

A model asked to roll invented its results (QA of 2026-12-13). It now writes `[[roll:<formula>]]` where a result
belongs, and `models.output.CitationMarkers` puts `rolled(formula)` there while the text streams. The model never sees
a result, so it can state none, and a roll costs no further call.

The rules are the application's dice roller's: the frontend's `src/dice.ts` is their one definition, the backend's
`DiceFormula` copies them, and so does this module (the same matrix of formulas tests the three). A formula is a sum of
terms joined by `+` or `-`, each a product of factors joined by `*`; a factor is a dice group `[N]dS` or a whole number
without leading zeros; white space only at either end and around a sign. S runs from 2 to 1000, N from 1 to 100 with at
most 100 dice in all, a number from 0 to 1000, the largest total to `MAX_TOTAL`, and at least one dice group is needed.
One thing is this module's alone, since a chat has no other way to say it: a group may keep only its highest or lowest
dice, `4d6kh3` or `2d20kl1` (`k` alone keeps the highest), from one of them to all. And one more: `rolled` takes up to
`SUMMED_DICE` dice where the dice roller stops at `MAX_DICE`, and past that number it shows the total alone, since a
list of hundreds of dice is read by nobody; then no dice may be left out, which only such a list would show.
Each die comes from the system's secure random source, with no bias.

A roll read in a table is the exception to "the model never sees a result": to name the entry that came up, it must.
So is a roll that the answer builds on, such as the attributes of a character sheet, whose other numbers depend on
them. For such a request alone (`lanes.plan.SearchPlan.reads_roll`) a `Tray` is rolled before the answer is written
and shown to the model, and the markers of that answer take their dice from it, in order: what the GM reads is still
this code's roll, whatever the model writes beside it.
"""

from __future__ import annotations

import math
import re
import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass

MIN_SIDES = 2
MAX_SIDES = 1000
MAX_DICE = 100
SUMMED_DICE = 1000
# A tray's kinds of dice, and how many of each it holds: enough for six attributes of four dice each.
TRAY_SIDES = (3, 4, 6, 8, 10, 12, 20, 100)
TRAY_DICE = 36
MAX_NUMBER = 1000
MAX_TOTAL = 1_000_000_000

# JavaScript's `\s`, which the frontend's rules are written with: Python's differs (U+0085 and U+FEFF among others).
_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_AROUND_SIGN = re.compile(rf"[{_SPACE}]*([+*-])[{_SPACE}]*")
_ENDS = re.compile(rf"^[{_SPACE}]+|[{_SPACE}]+$")
_FACTOR = re.compile(
    r"(?:([1-9][0-9]{0,3})?d([1-9][0-9]{0,3})(?:k([hl]?)([1-9][0-9]{0,2}))?|(0|[1-9][0-9]{0,3}))", re.ASCII
)
_LOWER = str.maketrans("DKHL", "dkhl")

# A whole number from 0 up to, not including, its argument.
Draw = Callable[[int], int]


@dataclass(frozen=True)
class Factor:
    """A dice group (`count` dice of `sides`, of which `keep` count: the highest, or the `lowest`), or a number
    (`sides` 0, `count` its value)."""

    count: int
    sides: int = 0
    keep: int = 0
    lowest: bool = False

    @property
    def most(self) -> int:
        return self.keep * self.sides if self.sides else self.count

    def kept(self, results: list[int]) -> list[int]:
        """The dice that count, in the order they were rolled; of equal ones, the first rolled."""
        order = sorted(range(len(results)), key=lambda at: results[at] if self.lowest else -results[at])
        return [results[at] for at in sorted(order[: self.keep])]

    @property
    def text(self) -> str:
        return f"{self.count}d{self.sides}" if self.sides else str(self.count)


@dataclass(frozen=True)
class Term:
    """Factors multiplied together, added (`sign` 1) or taken away (-1)."""

    sign: int
    factors: tuple[Factor, ...]


def _factor(text: str, most: int) -> Factor | None:
    read = _FACTOR.fullmatch(text)
    if read is None:
        return None
    count, sides, which, keep, number = read.groups()
    if number is not None:
        return Factor(int(number)) if int(number) <= MAX_NUMBER else None
    dice = int(count or 1)
    group = Factor(dice, int(sides), int(keep or dice), which == "l")
    fits = dice <= most and MIN_SIDES <= group.sides <= MAX_SIDES and group.keep <= dice
    return group if fits else None


def _dice(terms: Iterable[Term]) -> int:
    """How many dice the terms roll."""
    return sum(one.count for term in terms for one in term.factors if one.sides)


def parse(text: str, most_dice: int = MAX_DICE) -> tuple[Term, ...] | None:
    """The terms of a formula of at most `most_dice` dice, or None for a text that is none (see the module)."""
    joined = _AROUND_SIGN.sub(r"\1", _ENDS.sub("", text)).translate(_LOWER)
    # The signs between the terms, kept as pieces of their own: term, sign, term, sign, ...
    pieces = ["+", *re.split(r"([+-])", joined)]
    terms: list[Term] = []
    for sign, body in zip(pieces[::2], pieces[1::2], strict=True):
        factors = [_factor(one, most_dice) for one in body.split("*")]
        known = tuple(one for one in factors if one is not None)
        if len(known) != len(factors):
            return None
        terms.append(Term(-1 if sign == "-" else 1, known))
    most = sum(math.prod(one.most for one in term.factors) for term in terms)
    return tuple(terms) if 1 <= _dice(terms) <= most_dice and most <= MAX_TOTAL else None


def normalised(terms: tuple[Term, ...]) -> str:
    """The formula with no white space and every count written, as the dice roller shows it; which dice are kept is
    not in it (`rolled` shows them)."""
    signed = "".join(("-" if term.sign < 0 else "+") + "*".join(one.text for one in term.factors) for term in terms)
    return signed.removeprefix("+")


def rolled(text: str, draw: Draw = secrets.randbelow) -> str | None:
    """The roll of a formula as the GM reads it, in no language: the formula, each die and the total, "2d6+3 (4, 5) =
    12"; each group named when there are several, "1d8+2d6 (1d8: 5 · 2d6: 3, 4) = 12"; "1d20 = 13" for one die alone. A
    group that keeps some of its dice shows them after an arrow, "4d6 (3, 2, 2, 5 → 3, 2, 5) = 10". Past `MAX_DICE` dice
    the total stands alone, "500d6 = 1771". None for a text that is no formula: nothing is rolled for it."""
    terms = parse(text, SUMMED_DICE)
    if terms is None:
        return None
    summed = _dice(terms) > MAX_DICE
    if summed and any(one.sides and one.keep < one.count for term in terms for one in term.factors):
        return None
    groups: list[tuple[str, str]] = []
    total = 0
    for term in terms:
        product = term.sign
        for one in term.factors:
            if not one.sides:
                product *= one.count
                continue
            rolls = [draw(one.sides) + 1 for _ in range(one.count)]
            kept = one.kept(rolls)
            shown = ", ".join(map(str, rolls))
            groups.append((one.text, f"{shown} → {', '.join(map(str, kept))}" if len(kept) < len(rolls) else shown))
            product *= sum(kept)
        total += product
    formula = normalised(terms)
    if summed:
        return f"{formula} = {total}"
    if len(groups) == 1:
        ((name, results),) = groups
        alone = formula == name and name.startswith("1d")
        return f"{formula} = {total}" if alone else f"{formula} ({results}) = {total}"
    return f"{formula} ({' · '.join(f'{name}: {results}' for name, results in groups)}) = {total}"


class Tray:
    """Dice rolled before an answer is written: `TRAY_DICE` of each of `TRAY_SIDES`. `draw` hands them over in order,
    as a `Draw` for `rolled`; a kind it does not hold, or one that ran out, is rolled then."""

    def __init__(self, draw: Draw = secrets.randbelow) -> None:
        self._draw = draw
        self.dice = {sides: tuple(draw(sides) + 1 for _ in range(TRAY_DICE)) for sides in TRAY_SIDES}
        self._left = {sides: iter(values) for sides, values in self.dice.items()}

    def draw(self, sides: int) -> int:
        value = next(self._left.get(sides, iter(())), None)
        return self._draw(sides) if value is None else value - 1

    def rolled(self, text: str) -> str | None:
        """The roll of a formula (`rolled`) with this tray's next dice."""
        return rolled(text, self.draw)
