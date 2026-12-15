"""The search plan of a turn (no contract change): what the search is given beside the GM's own words.

Two things made a search miss what the library holds (QA of 2026-12-13): a request in one language does not find a name
a book prints in another ("besta pesada", "Heavy Crossbow"), and one search for a whole character sheet or encounter
finds some of its parts only. The call that decides a turn's kind (`lanes.turn`) therefore also answers:

- `names`: the names of the game elements the request is about, as a book in the other language prints them. They are
  added in brackets after the text that is searched (`with_names`), for a question and for a draft;
- `searches`: for a draft only, one short query for each part of the content a library holds in a place of its own
  (what a character is made of in the game at hand; each creature of an encounter). Each is one more search, whose
  passages join the draft's own (`lanes.draft.DraftJob.sources`). The library may hold any game, so the prompt names no
  game's parts: it used to list one game's, and every character was searched as if it belonged to that game;
- `readsRoll`: whether the request asks for a roll whose result is read in a table, a list of outcomes or a count of
  successes, or built on (a character whose attributes are rolled). The dice are then rolled before the answer is
  written (`dice.Tray`), so it can name the entry or work out the numbers that depend on them.

A name is also searched alone (`name_passes`): in a long question the entry of the thing it names may rank below
passages that only share its other words (QA of 2026-12-13: "Adult Red Dragon" alone finds the stat block that the
whole question missed). Only passages that hold the name are kept of such a search (`holds`). It runs also when the
first search found the entry: the room for whole sections may have gone to other passages before it, and the name's own
search brings the rest of it.

A planned query keeps the first passages it finds, then those under the title of something the plan names (`titled`)
and the tables it asks for (`tabled`): the weapon table of a book, filed under the title of the rule printed before it,
reached no character sheet, and the sheets had no weapon damage (QA of 2026-12-14).

A plan only steers the search. It comes from a model, so nothing of it is ever written in the prompt of the answer or
of the draft, shown to the GM or logged (counts only): the answer still rests on the passages alone. It is checked
(`checked_plan`) and trusted in nothing: an entry that is no text, blank, too long or repeated is left out, and so is
one past `NAMES_MAX` or `SEARCHES_MAX`; whatever is wrong with a plan, the decision it came with stands and the request
is searched as before.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from gmshield_worker.ingestion.passages import CELL_SEPARATOR
from gmshield_worker.retrieval.keywords import flat

# The most names and queries a plan keeps, and the longest of each, in code points.
NAMES_MAX = 6
NAME_LENGTH = 80
SEARCHES_MAX = 13
SEARCH_LENGTH = 200
# The most names searched alone, the plan's first ones: each is one more search while the GM waits.
NAME_PASSES = 3
# What makes a passage a table, and how many of its column titles a query holds when it asks for that table.
TABLE_ROWS = 3
TABLE_HEADINGS = 2
_TABLE_WORD = re.compile(r"\b(?:tables?|tabelas?)\b")


@dataclass(frozen=True)
class SearchPlan:
    """What a turn's search is given beside the request. Never printed: it says what the GM asked about."""

    names: tuple[str, ...] = field(default=(), repr=False)
    searches: tuple[str, ...] = field(default=(), repr=False)
    # Whether the request asks for a roll that is read in a table or a list of outcomes, or built on (`dice.Tray`).
    reads_roll: bool = False


NO_PLAN = SearchPlan()


def _entries(raw: object, most: int, length: int) -> tuple[str, ...]:
    """The texts of `raw` worth searching, each made one line: not blank, at most `length` code points, none twice
    (case aside), the first `most` of them."""
    if not isinstance(raw, list):
        return ()
    kept: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, str):
            continue
        line = " ".join(item.split())
        if line and len(line) <= length:
            kept.setdefault(line.casefold(), line)
    return tuple(kept.values())[:most]


def checked_plan(parsed: object, *, searches: bool) -> SearchPlan:
    """The plan of the model's answer, as the module says; its queries only with `searches` (a draft's)."""
    if not isinstance(parsed, dict):
        return NO_PLAN
    return SearchPlan(
        names=_entries(parsed.get("names"), NAMES_MAX, NAME_LENGTH),
        searches=_entries(parsed.get("searches"), SEARCHES_MAX, SEARCH_LENGTH) if searches else (),
        reads_roll=parsed.get("readsRoll") is True,
    )


def holds(text: str, name: str) -> bool:
    """Whether `text` holds `name` as whole words, case, accents and white space aside: "elfa" does not hold "Elf"."""
    return re.search(rf"(?<!\w){re.escape(flat(name))}(?!\w)", flat(text)) is not None


def with_names(query: str, names: Sequence[str]) -> str:
    """`query` followed by the names it does not hold yet, in brackets; `query` itself when it holds them all
    (`holds`)."""
    missing = [name for name in names if not holds(query, name)]
    return f"{query} ({', '.join(missing)})" if missing else query


def titled(path: Sequence[str], names: Sequence[str]) -> bool:
    """Whether a passage's section path holds one of `names`: it is a part of that thing's own entry or chapter."""
    return any(holds(title, name) for title in path for name in names)


def tabled(text: str, query: str) -> bool:
    """Whether a passage is a table that `query` asks for: rows of cells (as `ingestion.passages.table_text` writes
    them), when the query says it wants a table or holds `TABLE_HEADINGS` of the titles of its columns. A book's table
    may stand under the title of whatever came before it, so its section says nothing of what it holds."""
    rows = [line for line in text.split("\n") if CELL_SEPARATOR in line]
    if len(rows) < TABLE_ROWS:
        return False
    if _TABLE_WORD.search(flat(query)) is not None:
        return True
    headings = {cell.strip() for cell in rows[0].split(CELL_SEPARATOR) if cell.strip()}
    return sum(holds(query, heading) for heading in headings) >= TABLE_HEADINGS


def name_passes(names: Sequence[str], searches: Sequence[str] = ()) -> tuple[str, ...]:
    """The names to search alone, the first `NAME_PASSES` that no planned search already holds."""
    wanted = [name for name in names if not any(holds(search, name) for search in searches)]
    return tuple(wanted[:NAME_PASSES])
