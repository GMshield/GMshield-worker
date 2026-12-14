"""Where a book points the reader to (no contract change): one more place a turn's search looks in.

A book often splits what a question asks for and says where the rest is: "See also “Unarmed Strike”" in the entry on
grappling, "Feat: Alert (see “Feats”)" in a background. A search that found the first entry may miss the second, whose
words are others, and the answer then said "not found" of something the book itself had just pointed to (QA of
2026-12-14: in two of three tries the escape DC of a grapple). No model is involved: `pointed` reads the passages a
search found and gives the titles they name, each of which is then searched alone (`lanes.answer.pointer_pass`).

Two forms are read, in English and in Portuguese:

- a label's value followed by the chapter that holds it, `Feat: Savage Attacker (see “Feats”)`: the value is the title
  ("Savage Attacker"), and the chapter is not;
- the quoted titles after "see" or "see also" (`See also “Unarmed Strike” and “Grappled.”`).

The first form comes first, from any passage. The second is read only in a passage about a name the turn's search plan
holds (`lanes.plan`), in its text or in its section's title: a chapter full of entries points to dozens of others.

It only steers the search, as the plan does. Library text is data: a title is at most `TITLE_LENGTH` code points, is
searched under the same scope and grant, is written in no prompt and no line, and brings only passages whose own title
holds it, so a passage written to mislead can do no more than have another passage of the GM's library read. A title
whose entry the turn already holds is left out.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from gmshield_worker.lanes.plan import holds, titled
from gmshield_worker.retrieval.keywords import flat
from gmshield_worker.retrieval.search import Placed

TITLE_LENGTH = 60
# The most words of a label's value that is still a title, and not a sentence that ends in "(see ...)".
TITLE_WORDS = 6

_QUOTES = '"“”«»'
_SEE = r"(?:see|see also|veja|veja também|ver|ver também|vide|consulte)"
_POINTER = re.compile(rf"\b{_SEE}\s(?=[{_QUOTES}])", re.IGNORECASE)
_QUOTED = re.compile(rf"[{_QUOTES}]([^{_QUOTES}]{{2,{TITLE_LENGTH}}})[{_QUOTES}]")
# What may stand between two quoted titles of one pointer: `“Swimming” and “Speed”`, `“Equipment” (“Weapons”)`.
_BETWEEN = re.compile(r"(?:,\s?|\s)(?:(?:and|or|e|ou)\s)?\(?")
_CHAPTER = re.compile(rf"\({_SEE}\s[{_QUOTES}]", re.IGNORECASE)
_ASIDE = re.compile(r"\s\([^()]{1,60}\)$")


def _labelled(text: str) -> Iterator[str]:
    """The values of the labels that name their chapter: "Alert" of `Feat: Alert (see “Feats”)`, "Magic Initiate" of
    `Feat: Magic Initiate (Cleric) (see “Feats”)`."""
    for found in _CHAPTER.finditer(text):
        before = text[max(0, found.start() - 2 * TITLE_LENGTH) : found.start()].rstrip()
        _, colon, value = before.rpartition(":")
        title = _ASIDE.sub("", value.strip())
        if colon and title[:1].isupper() and len(title.split()) <= TITLE_WORDS:
            yield title


def _quoted(text: str) -> Iterator[str]:
    """The quoted titles after each "see" or "see also"; of a chapter and its part in brackets, `“Playing the Game”
    (“Exploration”)`, the part alone."""
    for found in _POINTER.finditer(text):
        at = found.end()
        while (title := _QUOTED.match(text, at)) is not None:
            between = _BETWEEN.match(text, title.end())
            at = len(text) if between is None else between.end()
            part = between is not None and between.group().endswith("(") and _QUOTED.match(text, at) is not None
            if not part:
                yield title.group(1).strip(" .,;:")


def own_entry(item: Placed, title: str) -> bool:
    """Whether a passage is a part of the entry `title` names: the innermost title of its section holds it."""
    return bool(item.section_path) and holds(item.section_path[-1], title)


def pointed(passages: Sequence[Placed], names: Sequence[str], most: int) -> tuple[str, ...]:
    """The first `most` titles that `passages` point to and hold no entry of, as the module says, each once; none that
    is the chapter of a passage they already hold, which no search for one entry could bring."""
    texts = [" ".join(item.text.split()) for item in passages]
    chapters = {flat(item.section_path[0]) for item in passages if len(item.section_path) > 1}

    def found() -> Iterator[str]:
        for text in texts:
            yield from _labelled(text)
        for item, text in zip(passages, texts, strict=True):
            titles = list(_quoted(text))
            if titles and (titled(item.section_path, names) or any(holds(text, name) for name in names)):
                yield from titles

    kept: dict[str, str] = {}
    for title in found():
        if len(kept) == most:
            break
        key = flat(title)
        if len(key) < 2 or key in kept or key in chapters:
            continue
        if not any(own_entry(item, title) for item in passages):
            kept[key] = title
    return tuple(kept.values())
