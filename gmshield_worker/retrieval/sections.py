"""Whole sections around the passages a search found (internal contract 1.39.0), so the model reads a whole entry.

A book's entry (a monster's stat block, a rule of two pages) is cut into several passages, and a search finds them one
by one: a hit on a monster's "Actions" holds neither its armor class nor its hit points. Two things are done to a
question's or a draft's ranked passages (`search.find_sources`), both on text the job may already read:

1. `distinct`: the same book may be in a system twice, so a passage whose text repeats one ranked before it in the same
   tier (`keywords.flat`: folded, white space as one space) is dropped, and the next ranked one takes its place: the
   tier still hands over its limit of different passages when it has them.
2. `whole_sections`: the backend is asked for the section each handed passage belongs to
   (`POST …/passages/sections`: the neighbouring passages of its largest enclosing section path within 8,000 code
   points; the rule is the backend's, the worker works out no section), and `expand` puts the missing pieces beside the
   passage that brought them, in reading order, each once. A piece is an ordinary handed passage, with its own id, so
   the model cites it as any other.

The budget: `SECTION_BUDGET` code points of added text for the whole job, spent on each tier's best passage first (the
campaign's, the system's, the other's, then each one's second, ...), a section's missing pieces added all or none; one
that does not fit is left out and a later, smaller one may still fit. What the search found is never dropped for it. A
piece whose text the tier already hands over under the same place (the twin of a book uploaded twice: one path ends
with the other, since an older pipeline wrote shorter ones) is neither added nor paid for.

The call only completes a search that already has its answer: a 404 (a backend before 1.39.0), a refusal, a failure, an
answer out of the contract or `SECTIONS_BUDGET_SECONDS` spent leaves the passages as they were, with the line
`retrieval.sections_unavailable`. Lines carry counts and seconds only, never a text, a title or an id.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Protocol

from gmshield_worker.backend.client import ClaimedJob, ReadPassage, SectionsAnswer
from gmshield_worker.log import TraceLog
from gmshield_worker.retrieval.keywords import flat

# The most text the sections may add to a job's passages, every tier together, in code points.
SECTION_BUDGET = 24_000
# How long a search waits for its passages' sections; past it, it goes on without them.
SECTIONS_BUDGET_SECONDS = 1.0
# The line of a sections call that gave nothing to use (timeout, refusal, failure, an older backend).
SECTIONS_UNAVAILABLE = "retrieval.sections_unavailable"
SECTIONS_DONE = "retrieval.sections_done"

type Sections = Mapping[str, Sequence[ReadPassage]]


class SectionReader(Protocol):
    """Reading the sections of passages by id under the claim's grant (`backend.client.JobsApi`, or a stand-in in
    tests)."""

    def passage_sections(self, job: ClaimedJob, ids: list[str]) -> SectionsAnswer: ...


def distinct(read: Sequence[ReadPassage], limit: int) -> tuple[list[ReadPassage], int]:
    """The first `limit` passages of each tier whose texts differ, in their order, and how many repeated texts were
    passed over to find them."""
    kept: list[ReadPassage] = []
    seen: dict[str, set[str]] = {}
    repeated = 0
    for item in read:
        texts = seen.setdefault(item.tier, set())
        if len(texts) == limit:
            continue
        text = flat(item.text)
        if text in texts:
            repeated += 1
            continue
        texts.add(text)
        kept.append(item)
    return kept, repeated


@dataclass(frozen=True)
class Expanded:
    """The passages with their sections' missing pieces, and the counts: the sections that added a piece, the pieces,
    their code points, and the sections the budget left out."""

    passages: list[ReadPassage]
    sections: int = 0
    added: int = 0
    added_text: int = 0
    left_out: int = 0


@dataclass
class _Tier:
    """A tier's passages while its sections are added: their ids in order, the found ones no section has placed yet, and
    each one's flattened text with the section paths it was handed under."""

    order: list[str] = field(default_factory=list)
    loose: set[str] = field(default_factory=set)
    texts: dict[str, list[list[str]]] = field(default_factory=dict)

    def give(self, item: ReadPassage) -> None:
        self.texts.setdefault(flat(item.text), []).append(item.section_path)

    def repeats(self, item: ReadPassage) -> bool:
        """Whether the tier already hands over this text under the same place."""
        return any(_same_place(path, item.section_path) for path in self.texts.get(flat(item.text), ()))

    def place(self, found: str, section: list[str]) -> None:
        """Puts the section's passages (`found` among them) beside `found` in reading order: those not in the list yet,
        and the found ones no section has placed; one an earlier section placed stays where it is."""
        for passage_id in section:
            if passage_id != found and passage_id in self.loose:
                self.order.remove(passage_id)
        at = section.index(found)
        beside = found
        for passage_id in section[at + 1 :]:
            if passage_id not in self.order:
                self.order.insert(self.order.index(beside) + 1, passage_id)
            beside = passage_id
        beside = found
        for passage_id in reversed(section[:at]):
            if passage_id not in self.order:
                self.order.insert(self.order.index(beside), passage_id)
            beside = passage_id
        self.loose.difference_update(section)


def _same_place(one: Sequence[str], other: Sequence[str]) -> bool:
    """Whether one section path ends with the other: the same place of the same book, read by two pipelines."""
    short, long = sorted((list(one), list(other)), key=len)
    return not short or long[-len(short) :] == short


def _by_rank(passages: Sequence[ReadPassage], first: Collection[str] = ()) -> list[ReadPassage]:
    """Each tier's first passage, then each one's second, and so on, the tiers in the order they come; those in `first`
    before all others."""
    ranks: dict[str, int] = {}
    ranked: list[tuple[int, ReadPassage]] = []
    for item in passages:
        rank = ranks.get(item.tier, 0)
        ranks[item.tier] = rank + 1
        ranked.append((rank, item))
    return [item for _, item in sorted(ranked, key=lambda entry: (entry[1].passage_id not in first, entry[0]))]


def expand(
    passages: Sequence[ReadPassage],
    sections: Sections,
    budget: int = SECTION_BUDGET,
    held: Collection[str] = (),
    first: Collection[str] = (),
) -> Expanded:
    """`passages` (in rank order, tier by tier) with the missing pieces of their `sections` (by the passage's id), as
    the module says. The pieces `held`, which an earlier search of the same job handed over, are neither added nor paid
    for. The sections of the passages in `first` are paid for before any other."""
    by_id = {item.passage_id: item for item in passages}
    tiers: dict[str, _Tier] = {}
    for item in passages:
        tier = tiers.setdefault(item.tier, _Tier())
        tier.order.append(item.passage_id)
        tier.loose.add(item.passage_id)
        tier.give(item)
    used = grown = added = left_out = 0
    for item in _by_rank(passages, first):
        tier = tiers[item.tier]
        section = sections.get(item.passage_id, ())
        missing = [
            piece
            for piece in section
            if piece.passage_id not in by_id and piece.passage_id not in held and not tier.repeats(piece)
        ]
        cost = sum(len(piece.text) for piece in missing)
        if used + cost > budget:
            left_out += 1
            continue
        for piece in missing:
            by_id[piece.passage_id] = piece
            tier.give(piece)
        used += cost
        added += len(missing)
        grown += bool(missing)
        if section:
            tier.place(item.passage_id, [piece.passage_id for piece in section if piece.passage_id in by_id])
    ordered = [by_id[passage_id] for tier in tiers.values() for passage_id in tier.order]
    return Expanded(ordered, grown, added, used, left_out)


@dataclass(frozen=True)
class _Answer:
    """What one sections call gave: the checked sections, or None with why (`reason`) and the status."""

    sections: Sections | None
    reason: str = ""
    status: int = 0


def _checked(answer: SectionsAnswer, asked: Sequence[ReadPassage]) -> _Answer:
    """The answer's sections by id; None with a refusal's code, or `invalid` for an answer out of the contract: not one
    section per passage asked, in order, each holding its own passage once and no passage twice or of another tier."""
    if answer.status != 200:
        return _Answer(None, answer.code or "status", answer.status)
    read = answer.sections
    if read is None or [item.passage_id for item in read] != [item.passage_id for item in asked]:
        return _Answer(None, "invalid", answer.status)
    for item, section in zip(asked, read, strict=True):
        ids = [piece.passage_id for piece in section.passages]
        if item.passage_id not in ids or len(set(ids)) != len(ids):
            return _Answer(None, "invalid", answer.status)
        if any(piece.tier != item.tier for piece in section.passages):
            return _Answer(None, "invalid", answer.status)
    return _Answer({section.passage_id: section.passages for section in read})


def _ask(reader: SectionReader, job: ClaimedJob, asked: Sequence[ReadPassage]) -> _Answer:
    """The sections of these passages, checked. Never raises: they only complete a search that has its passages."""
    try:
        answer = reader.passage_sections(job, [item.passage_id for item in asked])
    except Exception as error:  # any failure of the call leaves the search as it was
        return _Answer(None, f"transport:{type(error).__name__}")
    return _checked(answer, asked)


def whole_sections(
    reader: SectionReader,
    job: ClaimedJob,
    passages: list[ReadPassage],
    *,
    log: TraceLog,
    seconds: float = SECTIONS_BUDGET_SECONDS,
    budget: int = SECTION_BUDGET,
    held: Collection[str] = (),
    first: Collection[str] = (),
) -> list[ReadPassage]:
    """`passages` with their sections' missing pieces but those `held`, those of `first` paid for before the others, as
    the module says; the same passages when the
    call gives nothing to use within `seconds`."""
    if not passages:
        return passages
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sections")
    try:
        answer = pool.submit(_ask, reader, job, passages).result(timeout=seconds)
    except FutureTimeout:
        answer = _Answer(None, "timeout")
    finally:
        # A late answer is not waited for: its thread ends on its own, its answer unread.
        pool.shutdown(wait=False, cancel_futures=True)
    spent = round(time.monotonic() - started, 3)
    job_id = str(job.job_id)
    if answer.sections is None:
        log.warn(SECTIONS_UNAVAILABLE, jobId=job_id, reason=answer.reason, status=answer.status, sectionsSeconds=spent)
        return passages
    expanded = expand(passages, answer.sections, budget, held, first)
    log.info(
        SECTIONS_DONE,
        jobId=job_id,
        asked=len(passages),
        sections=expanded.sections,
        added=expanded.added,
        addedText=expanded.added_text,
        leftOut=expanded.left_out,
        sectionsSeconds=spent,
    )
    return expanded.passages
