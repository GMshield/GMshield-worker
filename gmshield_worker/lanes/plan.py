"""The search plan of a turn (no contract change): what the search is given beside the GM's own words.

Two things made a search miss what the library holds (QA of 2026-12-13): a request in one language does not find a name
a book prints in another ("besta pesada", "Heavy Crossbow"), and one search for a whole character sheet or encounter
finds some of its parts only. The call that decides a turn's kind (`lanes.turn`) therefore also answers:

- `names`: the names of the game elements the request is about, as a book in the other language prints them. They are
  added in brackets after the text that is searched (`with_names`), for a question and for a draft;
- `searches`: for a draft only, one short query for each part of the content a library holds in a place of its own (a
  character's class, species and background; each creature of an encounter). Each is one more search, whose passages
  join the draft's own (`lanes.draft.DraftJob.sources`).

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

# The most names and queries a plan keeps, and the longest of each, in code points.
NAMES_MAX = 6
NAME_LENGTH = 80
SEARCHES_MAX = 4
SEARCH_LENGTH = 200


@dataclass(frozen=True)
class SearchPlan:
    """What a turn's search is given beside the request. Never printed: it says what the GM asked about."""

    names: tuple[str, ...] = field(default=(), repr=False)
    searches: tuple[str, ...] = field(default=(), repr=False)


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
    )


def with_names(query: str, names: Sequence[str]) -> str:
    """`query` followed by the names it does not hold yet, in brackets; `query` itself when it holds them all. A name
    is held only as whole words: "elfa" does not hold "Elf"."""
    written = query.casefold()
    missing = [name for name in names if not re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", written)]
    return f"{query} ({', '.join(missing)})" if missing else query
