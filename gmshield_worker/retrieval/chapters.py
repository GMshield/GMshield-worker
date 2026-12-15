"""Whole chapters of the book around a few passages (internal contract 1.42.0), for a draft to read all of each.

A procedure that a book gives over several pages (how a character is made, step by step) is cut into many passages, and
the searches of a draft find some of them: a sheet's sources held neither the page that turns ability scores into
modifiers nor the one on health at first level, so the draft left them blank (QA of 2026-12-15, NEW-S5). An entry is
cut the same way: a wizard's sheet had parts of the wizard's entry but not the table of what every wizard starts with,
and a level 5 cleric's lost its subclass's level 5 spells (QA of 2026-12-15, tenth rerun). `whole_chapters` asks the
backend, in one call, for the chapter each seed belongs to (`POST …/passages/chapters`: the neighbouring passages of its
largest enclosing section path within 40,000 code points; the rule is the backend's, the worker works out no chapter)
and gives the pieces the sources do not hold yet, chapter after chapter, each in reading order.

A piece is an ordinary handed passage, with its own id, so the model cites it as any other. One that the sources hold
already, or that an earlier chapter of the same call gave, by its id or by its text in the same tier (a book in a system
twice), is neither added nor paid for. Each chapter's pieces are added all or none, in the order of the seeds, within
`CHAPTER_BUDGET` code points for all of them; one that does not fit is left out and a later, smaller one may still fit.

The call only completes sources that a search already found: a 404 (a backend before 1.42.0), a refusal, a failure, an
answer out of the contract or `CHAPTER_BUDGET_SECONDS` spent leaves them as they were, with the line
`retrieval.chapter_unavailable`. Lines carry the seeds' tiers, counts and seconds only, never a text, a title or an id.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Protocol

from gmshield_worker.backend.client import ChaptersAnswer, ClaimedJob, ReadPassage
from gmshield_worker.log import TraceLog
from gmshield_worker.retrieval.keywords import flat

# The most text the chapters of one draft may add to its passages, in code points: a book's character creation chapter
# (on the SRD, 14,000 to 24,000 code points that the sources lacked) and the entries the request names (an SRD class is
# 6,000 to 27,000 code points whole), of which the sources hold some already.
CHAPTER_BUDGET = 72_000
# The most chapters one call asks for: the backend's limit.
MOST_CHAPTERS = 4
# How long a draft waits for the chapters; past it, it goes on without them.
CHAPTER_BUDGET_SECONDS = 2.0
CHAPTER_UNAVAILABLE = "retrieval.chapter_unavailable"
CHAPTER_DONE = "retrieval.chapter_done"
# The line of a draft that found no passage to read the chapter of (`search.chapter_seed`, `search.entry_seeds`).
CHAPTER_NONE = "retrieval.chapter_none"


class ChapterReader(Protocol):
    """Reading the chapters of passages by id under the claim's grant (`backend.client.JobsApi`, or a stand-in in
    tests)."""

    def passage_chapters(self, job: ClaimedJob, ids: list[str]) -> ChaptersAnswer: ...


@dataclass(frozen=True)
class Seed:
    """A passage whose chapter is read: its id and its tier."""

    passage_id: str
    tier: str


@dataclass(frozen=True)
class _Answer:
    """What the chapters call gave: each seed's chapter in reading order, in the order of the seeds, or None with why
    (`reason`) and the status."""

    chapters: list[list[ReadPassage]] | None
    reason: str = ""
    status: int = 0


def _checked(answer: ChaptersAnswer, seeds: Sequence[Seed]) -> _Answer:
    """The chapters; None with a refusal's code, or `invalid` for an answer out of the contract: not one chapter per
    seed, in order, each holding its seed once, no passage twice and none of another tier."""
    if answer.status != 200:
        return _Answer(None, answer.code or "status", answer.status)
    read = answer.chapters
    if read is None or [item.passage_id for item in read] != [seed.passage_id for seed in seeds]:
        return _Answer(None, "invalid", answer.status)
    for seed, chapter in zip(seeds, read, strict=True):
        ids = [piece.passage_id for piece in chapter.passages]
        if seed.passage_id not in ids or len(set(ids)) != len(ids):
            return _Answer(None, "invalid", answer.status)
        if any(piece.tier != seed.tier for piece in chapter.passages):
            return _Answer(None, "invalid", answer.status)
    return _Answer([list(chapter.passages) for chapter in read])


def _ask(reader: ChapterReader, job: ClaimedJob, seeds: Sequence[Seed]) -> _Answer:
    """The seeds' chapters, checked. Never raises: they only complete sources that a search found."""
    try:
        answer = reader.passage_chapters(job, [seed.passage_id for seed in seeds])
    except Exception as error:  # any failure of the call leaves the sources as they were
        return _Answer(None, f"transport:{type(error).__name__}")
    return _checked(answer, seeds)


@dataclass(frozen=True)
class Missing:
    """The pieces of a chapter that the sources do not hold yet, in reading order, and their code points."""

    pieces: list[ReadPassage]
    text: int


def missing(chapter: Sequence[ReadPassage], held: Sequence[ReadPassage]) -> Missing:
    """The pieces of `chapter` that `held` holds neither by id nor by text in the same tier (each piece once)."""
    ids = {item.passage_id for item in held}
    texts = {(item.tier, flat(item.text)) for item in held}
    pieces: list[ReadPassage] = []
    for piece in chapter:
        text = (piece.tier, flat(piece.text))
        if piece.passage_id in ids or text in texts:
            continue
        ids.add(piece.passage_id)
        texts.add(text)
        pieces.append(piece)
    return Missing(pieces, sum(len(piece.text) for piece in pieces))


@dataclass(frozen=True)
class Added:
    """What the chapters add: their pieces, chapter after chapter, and the counts: the chapters that added a piece, the
    pieces' code points and the chapters the budget left out."""

    pieces: list[ReadPassage]
    chapters: int = 0
    added_text: int = 0
    left_out: int = 0


def added(chapters: Sequence[Sequence[ReadPassage]], held: Sequence[ReadPassage], budget: int) -> Added:
    """The pieces of `chapters` that neither `held` nor an earlier chapter gives, each chapter all or none within
    `budget`, as the module says."""
    pieces: list[ReadPassage] = []
    grown = used = left_out = 0
    for chapter in chapters:
        lacking = missing(chapter, [*held, *pieces])
        if used + lacking.text > budget:
            left_out += 1
            continue
        pieces.extend(lacking.pieces)
        used += lacking.text
        grown += bool(lacking.pieces)
    return Added(pieces, grown, used, left_out)


def whole_chapters(
    reader: ChapterReader,
    job: ClaimedJob,
    seeds: Sequence[Seed],
    held: Sequence[ReadPassage],
    *,
    log: TraceLog,
    seconds: float = CHAPTER_BUDGET_SECONDS,
    budget: int = CHAPTER_BUDGET,
) -> list[ReadPassage]:
    """The pieces of the seeds' chapters (the first `MOST_CHAPTERS` different seeds) that `held` lacks, as the module
    says; none when there is no seed or the call gives nothing to use within `seconds`."""
    asked = list(dict.fromkeys(seeds))[:MOST_CHAPTERS]
    if not asked:
        return []
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chapter")
    try:
        answer = pool.submit(_ask, reader, job, asked).result(timeout=seconds)
    except FutureTimeout:
        answer = _Answer(None, "timeout")
    finally:
        # A late answer is not waited for: its thread ends on its own, its answer unread.
        pool.shutdown(wait=False, cancel_futures=True)
    spent = round(time.monotonic() - started, 3)
    job_id = str(job.job_id)
    tiers = [seed.tier for seed in asked]
    if answer.chapters is None:
        log.warn(
            CHAPTER_UNAVAILABLE,
            jobId=job_id,
            tiers=tiers,
            reason=answer.reason,
            status=answer.status,
            chapterSeconds=spent,
        )
        return []
    found = added(answer.chapters, held, budget)
    log.info(
        CHAPTER_DONE,
        jobId=job_id,
        tiers=tiers,
        chapterPassages=sum(map(len, answer.chapters)),
        chapters=found.chapters,
        added=len(found.pieces),
        addedText=found.added_text,
        leftOut=found.left_out,
        chapterSeconds=spent,
    )
    return found.pieces
