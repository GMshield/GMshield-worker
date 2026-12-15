"""A whole chapter of the book around one passage (internal contract 1.42.0), for a draft to read every step of it.

A procedure that a book gives over several pages (how a character is made, step by step) is cut into many passages, and
the searches of a draft find some of them: a sheet's sources held neither the page that turns ability scores into
modifiers nor the one on health at first level, so the draft left them blank (QA of 2026-12-15, NEW-S5).
`whole_chapter` asks the backend for the chapter one passage belongs to (`POST …/passages/chapters`: the neighbouring
passages of its largest enclosing section path within 40,000 code points; the rule is the backend's, the worker works
out no chapter) and adds the pieces the sources do not hold yet after the passages of their tier, in reading order.

A piece is an ordinary handed passage, with its own id, so the model cites it as any other. One that the sources hold
already, by its id or by its text in the same tier (a book in a system twice), is neither added nor paid for. The pieces
are added all or none, within `CHAPTER_BUDGET` code points.

The call only completes sources that a search already found: a 404 (a backend before 1.42.0), a refusal, a failure, an
answer out of the contract or `CHAPTER_BUDGET_SECONDS` spent leaves them as they were, with the line
`retrieval.chapter_unavailable`. Lines carry the seed's tier, counts and seconds only, never a text, a title or an id.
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

# The most text a chapter may add to a job's passages, in code points: the backend's own limit of a chapter.
CHAPTER_BUDGET = 40_000
# How long a draft waits for the chapter; past it, it goes on without it.
CHAPTER_BUDGET_SECONDS = 2.0
CHAPTER_UNAVAILABLE = "retrieval.chapter_unavailable"
CHAPTER_DONE = "retrieval.chapter_done"
# The line of a draft whose query found no passage to read the chapter of (`search.chapter_seed`).
CHAPTER_NONE = "retrieval.chapter_none"


class ChapterReader(Protocol):
    """Reading the chapters of passages by id under the claim's grant (`backend.client.JobsApi`, or a stand-in in
    tests)."""

    def passage_chapters(self, job: ClaimedJob, ids: list[str]) -> ChaptersAnswer: ...


@dataclass(frozen=True)
class Seed:
    """The passage whose chapter is read: its id and its tier."""

    passage_id: str
    tier: str


@dataclass(frozen=True)
class _Answer:
    """What the chapter call gave: the chapter's passages in reading order, or None with why (`reason`) and the
    status."""

    passages: list[ReadPassage] | None
    reason: str = ""
    status: int = 0


def _checked(answer: ChaptersAnswer, seed: Seed) -> _Answer:
    """The chapter's passages; None with a refusal's code, or `invalid` for an answer out of the contract: not one
    chapter, for the passage asked, holding it once, no passage twice and none of another tier."""
    if answer.status != 200:
        return _Answer(None, answer.code or "status", answer.status)
    read = answer.chapters
    if read is None or [item.passage_id for item in read] != [seed.passage_id]:
        return _Answer(None, "invalid", answer.status)
    ids = [piece.passage_id for piece in read[0].passages]
    if seed.passage_id not in ids or len(set(ids)) != len(ids):
        return _Answer(None, "invalid", answer.status)
    if any(piece.tier != seed.tier for piece in read[0].passages):
        return _Answer(None, "invalid", answer.status)
    return _Answer(list(read[0].passages))


def _ask(reader: ChapterReader, job: ClaimedJob, seed: Seed) -> _Answer:
    """The seed's chapter, checked. Never raises: it only completes sources that a search found."""
    try:
        answer = reader.passage_chapters(job, [seed.passage_id])
    except Exception as error:  # any failure of the call leaves the sources as they were
        return _Answer(None, f"transport:{type(error).__name__}")
    return _checked(answer, seed)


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


def whole_chapter(
    reader: ChapterReader,
    job: ClaimedJob,
    seed: Seed,
    held: Sequence[ReadPassage],
    *,
    log: TraceLog,
    seconds: float = CHAPTER_BUDGET_SECONDS,
    budget: int = CHAPTER_BUDGET,
) -> list[ReadPassage]:
    """The pieces of the seed's chapter that `held` lacks, in reading order, as the module says; none when the call
    gives nothing to use within `seconds` or they do not fit in `budget`."""
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chapter")
    try:
        answer = pool.submit(_ask, reader, job, seed).result(timeout=seconds)
    except FutureTimeout:
        answer = _Answer(None, "timeout")
    finally:
        # A late answer is not waited for: its thread ends on its own, its answer unread.
        pool.shutdown(wait=False, cancel_futures=True)
    spent = round(time.monotonic() - started, 3)
    job_id = str(job.job_id)
    if answer.passages is None:
        log.warn(
            CHAPTER_UNAVAILABLE,
            jobId=job_id,
            tier=seed.tier,
            reason=answer.reason,
            status=answer.status,
            chapterSeconds=spent,
        )
        return []
    found = missing(answer.passages, held)
    fits = found.text <= budget
    log.info(
        CHAPTER_DONE,
        jobId=job_id,
        tier=seed.tier,
        chapter=len(answer.passages),
        added=len(found.pieces) if fits else 0,
        addedText=found.text if fits else 0,
        leftOut=not fits,
        chapterSeconds=spent,
    )
    return found.pieces if fits else []
