"""Whole chapters and entries (internal contract 1.42.0, `retrieval.chapters`): a character creation draft reads every
step of the book's procedure and the whole entry of each name of its plan, of which its searches found only some.

The unit tests run `missing`, `chapter_seed`, `entry_seeds` and `whole_chapters` over made-up passages; the rest run a
character creation draft (`lanes.turn.AreaDraftJob`) against the backend's stand-in, whose `chapters` name the chapters
(the rule that works them out is the backend's). The library is a chapter of five pages on making a character, of which
the draft's own searches find the first and the last, among passages of a monk's entry that outrank the rest, and two
parts of that entry that no search brings."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID
from xml.sax.saxutils import escape

import httpx
import pytest
from langchain_core.messages import BaseMessage, HumanMessage
from qdrant_client import QdrantClient

from gmshield_worker.backend.client import ChaptersAnswer, ClaimedJob, JobsApi, ReadPassage, ReadSection
from gmshield_worker.lanes import answer, draft, turn
from gmshield_worker.lanes.plan import SearchPlan
from gmshield_worker.log import TraceLog, new_trace_id
from gmshield_worker.retrieval import chapters, embedding, keywords, search, store
from gmshield_worker.settings import PROVIDERS
from tests.conftest import StandIn, StandInPassage, log_lines
from tests.test_answer import FAKE, model_of, recording
from tests.test_search import CREDENTIAL, KEY, OWNER, fake_job, question_input, tier

# ---- the pure parts


def piece(passage_id: str, text: str = "", tier_name: str = "system") -> ReadPassage:
    return ReadPassage(passage_id, tier_name, 1, text or f"text of {passage_id}", ["Making a Character", passage_id])


def ids_of(passages: list[ReadPassage]) -> list[str]:
    return [item.passage_id for item in passages]


def test_the_missing_pieces_are_those_held_neither_by_id_nor_by_text_in_their_tier() -> None:
    chapter = [piece("a"), piece("b", "Step Two  Scores"), piece("c"), piece("d", "step two scores"), piece("e")]
    # A twin's text in another tier is that tier's own.
    held = [piece("a"), piece("x", "Step two scores"), piece("y", "text of e", "campaign")]

    found = chapters.missing(chapter, held)

    assert ids_of(found.pieces) == ["c", "e"]
    assert found.text == len("text of c") + len("text of e")


def ranking(name: str, *ids: str) -> search.TierRanking:
    return search.TierRanking(name, [(one, 1.0 / (rank + 60)) for rank, one in enumerate(ids)])


def ranked(
    *tiers: search.TierRanking, near: dict[str, float] | None = None, far: frozenset[str] = frozenset()
) -> search.Ranked:
    return search.Ranked(list(tiers), len(tiers), 0, 0, None, far=far, near=near or {})


def test_the_seed_is_the_first_passage_of_the_tier_most_like_the_query() -> None:
    campaign, system = ranking("campaign", "c1", "c2"), ranking("system", "s1", "s2")

    # The campaign comes first, but its first passage only shares a word with the query.
    assert search.chapter_seed(ranked(campaign, system, near={"c1": 0.4, "c2": 0.3, "s1": 0.7})) == chapters.Seed(
        "s1", "system"
    )
    # A pending passage has no similarity and a far one is no seed: the next of its tier is.
    near = {"c2": 0.6, "s1": 0.7, "s2": 0.65}
    assert search.chapter_seed(ranked(campaign, system, near=near, far=frozenset({"s1"}))) == chapters.Seed(
        "s2", "system"
    )
    # One tier: nothing to compare, its first passage.
    assert search.chapter_seed(ranked(system)) == chapters.Seed("s1", "system")
    assert search.chapter_seed(ranked(ranking("campaign"), system)) == chapters.Seed("s1", "system")
    # Several tiers that could not be compared, or none found: no chapter.
    assert search.chapter_seed(ranked(campaign, system)) is None
    assert search.chapter_seed(ranked(ranking("system"))) is None
    assert search.chapter_seed(ranked()) is None


class Reader:
    """A chapters route that answers, or raises, what a test gives."""

    def __init__(self, given: ChaptersAnswer | Exception, hold: threading.Event | None = None) -> None:
        self.given = given
        self.hold = hold
        self.asked: list[list[str]] = []

    def passage_chapters(self, job: ClaimedJob, ids: list[str]) -> ChaptersAnswer:
        self.asked.append(ids)
        if self.hold is not None:
            self.hold.wait(30)
        if isinstance(self.given, Exception):
            raise self.given
        return self.given


A, B, C = piece("a"), piece("b"), piece("c")
SEED = chapters.Seed("b", "system")


@pytest.mark.parametrize(
    ("given", "reason", "status"),
    [
        (ChaptersAnswer(404, code="request.not_found"), "request.not_found", 404),
        (ChaptersAnswer(404), "status", 404),
        (ChaptersAnswer(503, code="server.unavailable"), "server.unavailable", 503),
        (ChaptersAnswer(403, code="scope.passage_refused"), "scope.passage_refused", 403),
        (httpx.ConnectError("refused"), "transport:ConnectError", 0),
        (ChaptersAnswer(200), "invalid", 200),
        (ChaptersAnswer(200, []), "invalid", 200),
        (ChaptersAnswer(200, [ReadSection("a", [A, B])]), "invalid", 200),
        (ChaptersAnswer(200, [ReadSection("b", [A, B]), ReadSection("b", [A, B])]), "invalid", 200),
        (ChaptersAnswer(200, [ReadSection("b", [A, C])]), "invalid", 200),
        (ChaptersAnswer(200, [ReadSection("b", [A, B, B])]), "invalid", 200),
        (ChaptersAnswer(200, [ReadSection("b", [A, B, piece("n", "", "campaign")])]), "invalid", 200),
    ],
)
def test_an_answer_that_gives_nothing_to_use_adds_nothing_with_one_line(
    given: ChaptersAnswer | Exception, reason: str, status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    reader = Reader(given)

    added = chapters.whole_chapters(reader, fake_job(), [SEED], [B], log=TraceLog("test", new_trace_id()))

    assert added == []
    assert reader.asked == [["b"]]
    (line,) = log_lines(capsys.readouterr().out)
    assert (line["event"], line["level"]) == (chapters.CHAPTER_UNAVAILABLE, "WARN")
    assert (line["reason"], line["status"]) == (reason, status)


def test_the_pieces_come_in_reading_order_all_or_none(capsys: pytest.CaptureFixture[str]) -> None:
    reader = Reader(ChaptersAnswer(200, [ReadSection("b", [A, B, C])]))
    log = TraceLog("test", new_trace_id())

    assert ids_of(chapters.whole_chapters(reader, fake_job(), [SEED], [B], log=log)) == ["a", "c"]
    # The held pieces cost nothing: the budget is spent on the two missing ones only.
    cost = len(A.text) + len(C.text)
    assert ids_of(chapters.whole_chapters(reader, fake_job(), [SEED], [B], log=log, budget=cost)) == ["a", "c"]
    assert chapters.whole_chapters(reader, fake_job(), [SEED], [B], log=log, budget=cost - 1) == []
    # No seed asks for nothing.
    assert chapters.whole_chapters(reader, fake_job(), [], [B], log=log) == []
    assert len(reader.asked) == 3

    lines = log_lines(capsys.readouterr().out)
    assert [(line["event"], line["added"], line["leftOut"]) for line in lines] == [
        (chapters.CHAPTER_DONE, 2, 0),
        (chapters.CHAPTER_DONE, 2, 0),
        (chapters.CHAPTER_DONE, 0, 1),
    ]
    assert [(line["chapterPassages"], line["tiers"]) for line in lines] == [(3, ["system"])] * 3


def test_several_chapters_are_read_in_one_call_each_all_or_none_within_one_budget(
    capsys: pytest.CaptureFixture[str],
) -> None:
    d, e, f, g = piece("d", "d" * 10), piece("e", "e" * 30), piece("f", "f" * 5), piece("g", "g" * 8)
    seeds = [chapters.Seed(name, "system") for name in ("a", "d", "f", "a", "g", "x")]
    reader = Reader(
        ChaptersAnswer(
            200,
            [
                ReadSection("a", [A, B]),
                ReadSection("d", [d, e]),
                # A piece an earlier chapter gave is neither added again nor paid for.
                ReadSection("f", [B, f]),
                ReadSection("g", [g]),
            ],
        )
    )

    pieces = chapters.whole_chapters(
        reader, fake_job(), seeds, [A], log=TraceLog("test", new_trace_id()), budget=len(B.text) + 15
    )

    # One call, the first four different seeds; the second chapter (40 code points) does not fit, the later ones do.
    assert reader.asked == [["a", "d", "f", "g"]]
    assert ids_of(pieces) == ["b", "f", "g"]
    (line,) = log_lines(capsys.readouterr().out)
    assert (line["chapters"], line["added"], line["addedText"], line["leftOut"]) == (3, 3, len(B.text) + 13, 1)
    assert line["chapterPassages"] == 7


def test_an_entry_is_read_from_the_first_passage_held_of_it() -> None:
    def handed(name: str, path: list[str], tier_name: str = "system") -> search.Handed:
        return search.Handed(name, tier_name, 1, f"text of {name}", path)

    held = [
        handed("h1", ["Lore", "Wizards of old"]),
        handed("h2", ["Classes", "Wizard", "Level 1: Spellcasting"], "campaign"),
        handed("h3", ["Classes", "Wizard"]),
        handed("h4", ["Origins", "Elf", "Trance"]),
    ]

    seeds = search.entry_seeds(held, [("Classes", "Wizard"), ("CLASSES", "wizard"), ("Origins", "Dwarf"), ()])

    assert seeds == [chapters.Seed("h2", "campaign"), chapters.Seed("h2", "campaign")]


def test_a_late_answer_is_not_waited_for(capsys: pytest.CaptureFixture[str]) -> None:
    hold = threading.Event()
    reader = Reader(ChaptersAnswer(200, [ReadSection("b", [A, B])]), hold)
    started = time.monotonic()
    try:
        added = chapters.whole_chapters(
            reader, fake_job(), [SEED], [B], log=TraceLog("test", new_trace_id()), seconds=0.05
        )
        took = time.monotonic() - started
    finally:
        hold.set()

    assert added == []
    assert took < 10
    (line,) = log_lines(capsys.readouterr().out)
    assert line["reason"] == "timeout"


# ---- through a character creation draft

BOOK = "019a0000-0000-7000-8000-0000000091e1"


def passage_id(number: int) -> str:
    return f"019a0000-0000-7000-8000-0000000091{number:02x}"


STEPS = [passage_id(number) for number in range(1, 6)]
OTHERS = [passage_id(number) for number in range(0x10, 0x20)]
STEP_TEXTS = [
    "Making a Character. Follow these steps in order to make your hero.",
    # The middle pages share no word with any query of the draft, so that only the chapter brings them.
    "Qelbrin: quattuor zarnos, tres maximi, sexies.",
    "Vorthal tabula: 10 aut 11 dat +0; 12 aut 13 dat +1.",
    "Prima sanitas: maximus zarnus plus vorthal Constitutionis.",
    "Step Five. Fill in the rest of your sheet: name, gear and appearance.",
]
ASKED = "Make a level 2 monk named Kai and roll the monk's abilities"
# What the searches rank: the request and the draft's further queries find the monk passages and the chapter's first
# and last pages; only the chapter query finds the chapter's opening first. Its middle pages are near nothing.
REQUEST = [1.0] + [0.0] * (embedding.DIMENSIONS - 1)
CREATION = [0.0, 1.0] + [0.0] * (embedding.DIMENSIONS - 2)
APART = [0.0, 0.0, 1.0] + [0.0] * (embedding.DIMENSIONS - 3)
MIDDLE = STEPS[1:4]
# A part of the monk's entry two levels below its title, which no search of the draft brings: only the entry's chapter.
HIDDEN = [passage_id(number) for number in range(0x30, 0x32)]
HIDDEN_TEXTS = ["Zentharo: quattuor gradus, vorthal plus duo.", "Mirevka: sexies zarnos, prima tabula."]


def ollama(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    chapter = embedding.query_input(turn.CREATION_QUERY)
    vectors = [CREATION if text == chapter else REQUEST for text in body["input"]]
    return httpx.Response(200, json={"model": body["model"], "embeddings": vectors})


def vector_of(name: str) -> list[float]:
    if name == STEPS[0]:
        return [0.0, 1.0, 0.1] + [0.0] * (embedding.DIMENSIONS - 3)
    return APART if name in MIDDLE or name in HIDDEN else REQUEST


@pytest.fixture(scope="module")
def book() -> QdrantClient:
    """The chapter's five pages and sixteen passages on a monk."""
    client = QdrantClient(":memory:")
    index = store.PassageStore(client)
    index.ensure_collection()
    texts = dict(zip(STEPS, STEP_TEXTS, strict=True)) | dict(zip(HIDDEN, HIDDEN_TEXTS, strict=True))
    for number, name in enumerate(OTHERS):
        texts[name] = f"Monk lore, part {number}."
    index.upsert(
        [
            store.Point(name, vector_of(name), keywords.keyword_vector(text, KEY), OWNER, BOOK, "rulebook", 1, None)
            for name, text in texts.items()
        ]
    )
    return client


def claimed(stand_in: StandIn) -> ClaimedJob:
    stand_in.credential = CREDENTIAL
    for name, text in zip(STEPS, STEP_TEXTS, strict=True):
        stand_in.passages[name] = StandInPassage(BOOK, text, ["Making a Character", name], 19)
    for number, name in enumerate(OTHERS):
        stand_in.passages[name] = StandInPassage(BOOK, f"Monk lore, part {number}.", ["Monk", str(number)], 40)
    for name, text in zip(HIDDEN, HIDDEN_TEXTS, strict=True):
        stand_in.passages[name] = StandInPassage(BOOK, text, ["Monk", "Level 5", name], 42)
    job_input = question_input(ASKED, [tier("system", [BOOK])])
    job_id = stand_in.offer("content.draft", job_input, new_trace_id(), model=model_of("azure-openai"))
    claim = JobsApi(stand_in.url, CREDENTIAL, providers=PROVIDERS).claim(UUID(job_id), new_trace_id())
    assert claim.job is not None
    return claim.job


def run(
    stand_in: StandIn,
    client: QdrantClient,
    job: ClaimedJob,
    chapter_query: str = turn.CREATION_QUERY,
    names: tuple[str, ...] = (),
) -> None:
    @contextmanager
    def opened() -> Iterator[store.PassageStore]:
        yield store.PassageStore(client)

    embedder = embedding.Embedder("http://stand-in-ollama:11434", transport=httpx.MockTransport(ollama))
    handler = turn.AreaDraftJob(
        JobsApi(stand_in.url, CREDENTIAL),
        embedder,
        opened,
        FAKE,
        area_rule=turn.AREA_RULES["character-creation"],
        area_label=turn.AREA_LABELS["character-creation"],
        chapter_query=chapter_query,
        plan=SearchPlan(names=names),
    )
    outcome = handler(job, threading.Event())
    assert outcome.outcome == "done", outcome


def user_message(seen: list[list[BaseMessage]]) -> str:
    return str(next(message for message in seen[0] if isinstance(message, HumanMessage)).content)


def asked_chapters(stand_in: StandIn) -> list[list[str]]:
    return [json.loads(item["body"])["ids"] for item in stand_in.requests if item["path"].endswith("/chapters")]


def test_a_character_creation_draft_reads_every_page_of_the_chapter_in_reading_order(
    stand_in: StandIn, book: QdrantClient, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.chapters = [STEPS]
    stand_in.sections = []
    seen: list[list[BaseMessage]] = []
    model = recording(seen)
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))

    run(stand_in, book, claimed(stand_in))

    asked = user_message(seen)
    places = [asked.index(f">{escape(text)}</passage>") for text in STEP_TEXTS]
    for text in STEP_TEXTS:
        assert asked.count(f">{escape(text)}</passage>") == 1
    # The pages the searches did not find come after the others, in the book's order.
    middle = [asked.index(f">{escape(STEP_TEXTS[at])}</passage>") for at in (1, 2, 3)]
    assert middle == sorted(middle)
    # Nothing after the first of them but the two others.
    assert asked[min(middle) :].count("<passage ") == 2
    assert len(places) == 5
    # Asked once, for the passage the chapter query ranked first.
    assert asked_chapters(stand_in) == [[STEPS[0]]]
    output = capsys.readouterr().out
    (done,) = [line for line in log_lines(output) if line["event"] == chapters.CHAPTER_DONE]
    assert (done["tiers"], done["chapterPassages"], done["added"], done["leftOut"]) == (["system"], 5, 3, 0)
    assert done["addedText"] == sum(map(len, STEP_TEXTS[1:4]))
    for said in ("Making a Character", "Vorthal", "Kai"):
        assert said not in output


@pytest.mark.parametrize("case", ["older", "refused", "other area"])
def test_without_the_chapter_the_draft_hands_over_what_its_searches_found(
    stand_in: StandIn,
    book: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    stand_in.sections = []
    stand_in.chapters = None if case == "older" else [STEPS]
    if case == "refused":
        stand_in.chapters_status = 403
    seen: list[list[BaseMessage]] = []
    model = recording(seen)
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))

    run(stand_in, book, claimed(stand_in), "" if case == "other area" else turn.CREATION_QUERY)

    asked = user_message(seen)
    assert f">{escape(STEP_TEXTS[2])}</passage>" not in asked
    lines: list[dict[str, Any]] = [*log_lines(capsys.readouterr().out)]
    unavailable = [line for line in lines if line["event"] == chapters.CHAPTER_UNAVAILABLE]
    if case == "other area":
        assert asked_chapters(stand_in) == []
        assert unavailable == []
    else:
        assert [line["status"] for line in unavailable] == [404 if case == "older" else 403]


def test_the_whole_entry_of_a_name_of_the_plan_comes_with_the_creation_chapter_in_one_call(
    stand_in: StandIn, book: QdrantClient, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.chapters = [STEPS, [*OTHERS, *HIDDEN]]
    stand_in.sections = []
    seen: list[list[BaseMessage]] = []
    model = recording(seen)
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))

    run(stand_in, book, claimed(stand_in), names=("Monk",))

    asked = user_message(seen)
    for text in (*STEP_TEXTS, *HIDDEN_TEXTS):
        assert asked.count(f">{escape(text)}</passage>") == 1
    (ids,) = asked_chapters(stand_in)
    assert ids[0] == STEPS[0]
    assert len(ids) == 2
    assert ids[1] in OTHERS
    # The entry's missing parts come after the chapter's, in reading order.
    places = [asked.index(f">{escape(text)}</passage>") for text in (STEP_TEXTS[3], *HIDDEN_TEXTS)]
    assert places == sorted(places)
    output = capsys.readouterr().out
    (done,) = [line for line in log_lines(output) if line["event"] == chapters.CHAPTER_DONE]
    assert (done["tiers"], done["chapters"], done["leftOut"]) == (["system", "system"], 2, 0)
    assert "Zentharo" not in output


def test_without_a_creation_passage_the_entries_are_still_read(
    stand_in: StandIn, book: QdrantClient, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.chapters = [STEPS, [*OTHERS, *HIDDEN]]
    stand_in.sections = []
    seen: list[list[BaseMessage]] = []
    model = recording(seen)
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))

    def failing(*_args: object, **_options: object) -> None:
        raise search.SearchFailed("retrieval.store_unavailable", retry=True)

    monkeypatch.setattr(search, "best_seed", failing)

    run(stand_in, book, claimed(stand_in), names=("Monk",))

    asked = user_message(seen)
    assert f">{escape(HIDDEN_TEXTS[0])}</passage>" in asked
    (ids,) = asked_chapters(stand_in)
    assert len(ids) == 1
    assert ids[0] in OTHERS
    lines = [line for line in log_lines(capsys.readouterr().out) if line["event"] == draft.GUIDANCE_UNAVAILABLE]
    assert [line["code"] for line in lines] == ["retrieval.store_unavailable"]
