"""Whole sections (internal contract 1.39.0, `retrieval.sections`): a question or a draft reads the whole entry its
search found one piece of, and a tier hands over different passages when a book was uploaded twice.

The unit tests run `distinct` and `expand` over made-up passages; the rest run `content.draft`, `question.answer` and
`find_sources` against the backend's stand-in, whose `sections` name the sections (the rule that works them out is the
backend's). The library is a Troll whose stat block was cut into four passages, of which a search finds only the last
two, among passages that outrank its first piece."""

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

from gmshield_worker.backend.client import ClaimedJob, JobsApi, ReadPassage, ReadSection, SectionsAnswer
from gmshield_worker.lanes import answer, draft, plan
from gmshield_worker.log import TraceLog, new_trace_id
from gmshield_worker.retrieval import embedding, keywords, search, sections, store
from gmshield_worker.settings import PROVIDERS
from tests.conftest import StandIn, StandInPassage, log_lines
from tests.test_answer import FAKE, every_event, model_of, recording
from tests.test_search import CREDENTIAL, KEY, OWNER, fake_job, question_input, tier

# ---- the pure parts


def piece(passage_id: str, text: str = "", tier_name: str = "system", path: list[str] | None = None) -> ReadPassage:
    return ReadPassage(passage_id, tier_name, 1, text or f"text of {passage_id}", path or ["Monsters", passage_id])


def ids_of(passages: list[ReadPassage]) -> list[str]:
    return [item.passage_id for item in passages]


def test_a_repeated_text_gives_its_place_to_the_next_ranked_passage_of_its_tier() -> None:
    read = [
        piece("a", "Troll  Actions\nMultiattack."),
        piece("a2", "troll actions multiattack."),
        piece("b", "Ogre"),
        piece("c", "Ettin"),
        piece("d", "Wight"),
        # The same text in another tier is that tier's own.
        piece("o", "Ogre", "other"),
    ]

    kept, repeated = sections.distinct(read, 3)

    assert ids_of(kept) == ["a", "b", "c", "o"]
    assert repeated == 1
    # Accents and case fold as the index's keywords do.
    assert ids_of(sections.distinct([piece("x", "AÇÃO"), piece("y", "ação")], 8)[0]) == ["x"]
    assert sections.distinct([], 8) == ([], 0)


def test_the_missing_pieces_stand_beside_the_passage_that_brought_them_in_reading_order_each_once() -> None:
    found = [piece("x"), piece("actions"), piece("y"), piece("traits")]
    troll = [piece("stats"), piece("skills"), piece("traits"), piece("actions"), piece("lair")]
    by_id = {"x": [piece("x")], "actions": troll, "y": [piece("y")], "traits": troll}

    expanded = sections.expand(found, by_id)

    # The section reads as one: the other found passage of it joins its place, and is there once.
    assert ids_of(expanded.passages) == ["x", "stats", "skills", "traits", "actions", "lair", "y"]
    assert (expanded.sections, expanded.added, expanded.left_out) == (1, 3, 0)
    assert expanded.added_text == sum(len(f"text of {name}") for name in ("stats", "skills", "lair"))


def test_sections_that_overlap_keep_each_passage_once_and_every_found_passage() -> None:
    found = [piece("b"), piece("d")]
    by_id = {
        "b": [piece("a"), piece("b"), piece("c")],
        "d": [piece("z"), piece("b"), piece("c"), piece("d"), piece("e")],
    }

    expanded = sections.expand(found, by_id)

    assert sorted(ids_of(expanded.passages)) == ["a", "b", "c", "d", "e", "z"]
    ordered = ids_of(expanded.passages)
    assert ordered.index("a") < ordered.index("b") < ordered.index("c")
    assert ordered.index("d") < ordered.index("e")
    assert expanded.added == 4


def test_the_budget_goes_to_each_tiers_best_passage_first_and_a_section_is_added_whole_or_not_at_all() -> None:
    def big(name: str, tier_name: str, size: int) -> ReadPassage:
        return piece(f"{name}-rest", name[0] * size, tier_name)

    found = [piece("c1", "", "campaign"), piece("c2", "", "campaign"), piece("s1"), piece("s2"), piece("s3")]
    by_id = {
        "c1": [found[0], big("c1", "campaign", 400)],
        "c2": [found[1], piece("c2-rest", "z" * 600, "campaign")],
        "s1": [found[2], big("s1", "system", 400)],
        "s2": [found[3], piece("s2-rest", "y" * 500)],
        "s3": [found[4], piece("s3-rest", "w" * 100)],
    }

    expanded = sections.expand(found, by_id, budget=900)

    # c1 and s1 (800) come before c2 and s2, which no longer fit; s3 does.
    assert ids_of(expanded.passages) == ["c1", "c1-rest", "c2", "s1", "s1-rest", "s2", "s3", "s3-rest"]
    assert (expanded.added_text, expanded.added, expanded.sections, expanded.left_out) == (900, 3, 3, 2)
    # No budget at all: what was found, as it was found.
    nothing = sections.expand(found, by_id, budget=0)
    assert ids_of(nothing.passages) == ids_of(found)
    assert (nothing.added, nothing.left_out) == (0, 5)


def test_the_sections_of_what_a_search_is_about_are_paid_for_before_a_better_ranked_ones() -> None:
    found = [piece("history", tier_name="campaign"), piece("rest"), piece("actions")]
    by_id = {
        "history": [found[0], piece("history-rest", "h" * 500, "campaign")],
        "rest": [found[1], piece("rest-rest", "r" * 500)],
        "actions": [piece("stats", "s" * 500), found[2]],
    }

    assert ids_of(sections.expand(found, by_id, budget=600).passages) == ["history", "history-rest", "rest", "actions"]
    expanded = sections.expand(found, by_id, budget=600, first=["actions"])
    assert ids_of(expanded.passages) == ["history", "rest", "stats", "actions"]
    assert (expanded.added, expanded.left_out) == (1, 2)


def test_the_twin_of_a_section_is_neither_added_nor_paid_for_but_another_monsters_like_text_is() -> None:
    stats = "Large Giant AC 15 HP 94"
    found = [
        piece("actions", "Rend.", path=["Monsters", "Troll", "Actions"]),
        # Of the book's other copy, which an older pipeline read: shorter paths.
        piece("traits2", "Regeneration.", path=["Troll", "Traits"]),
        piece("ogre", "Club.", path=["Monsters", "Ogre", "Actions"]),
    ]
    first = [
        piece("stats", stats, path=["Monsters", "Troll"]),
        piece("traits", "Regeneration.", path=["Monsters", "Troll", "Traits"]),
        found[0],
    ]
    second = [
        piece("stats2", stats, path=["Troll"]),
        found[1],
        piece("actions2", "Rend.", path=["Troll", "Actions"]),
    ]
    ogre = [piece("ogre-stats", stats, path=["Monsters", "Ogre"]), found[2]]

    expanded = sections.expand(found, {"actions": first, "traits2": second, "ogre": ogre})

    assert ids_of(expanded.passages) == ["stats", "actions", "traits2", "ogre-stats", "ogre"]
    assert expanded.added_text == 2 * len(stats)


class Reader:
    """A sections route that answers, or raises, what a test gives."""

    def __init__(self, given: SectionsAnswer | Exception, hold: threading.Event | None = None) -> None:
        self.given = given
        self.hold = hold
        self.asked: list[list[str]] = []

    def passage_sections(self, job: ClaimedJob, ids: list[str]) -> SectionsAnswer:
        self.asked.append(ids)
        if self.hold is not None:
            self.hold.wait(30)
        if isinstance(self.given, Exception):
            raise self.given
        return self.given


A, B = piece("a"), piece("b")


@pytest.mark.parametrize(
    ("given", "reason", "status"),
    [
        (SectionsAnswer(404, code="request.not_found"), "request.not_found", 404),
        (SectionsAnswer(404), "status", 404),
        (SectionsAnswer(503, code="server.unavailable"), "server.unavailable", 503),
        (SectionsAnswer(403, code="scope.passage_refused"), "scope.passage_refused", 403),
        (httpx.ConnectError("refused"), "transport:ConnectError", 0),
        (SectionsAnswer(200), "invalid", 200),
        (SectionsAnswer(200, [ReadSection("a", [A])]), "invalid", 200),
        (SectionsAnswer(200, [ReadSection("b", [B]), ReadSection("a", [A])]), "invalid", 200),
        (SectionsAnswer(200, [ReadSection("a", [piece("n")]), ReadSection("b", [B])]), "invalid", 200),
        (SectionsAnswer(200, [ReadSection("a", [A, A]), ReadSection("b", [B])]), "invalid", 200),
        (
            SectionsAnswer(200, [ReadSection("a", [A, piece("n", "", "campaign")]), ReadSection("b", [B])]),
            "invalid",
            200,
        ),
    ],
)
def test_an_answer_that_gives_nothing_to_use_leaves_the_passages_as_they_were_with_one_line(
    given: SectionsAnswer | Exception, reason: str, status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    reader = Reader(given)

    kept = sections.whole_sections(reader, fake_job(), [A, B], log=TraceLog("test", new_trace_id()))

    assert kept == [A, B]
    assert reader.asked == [["a", "b"]]
    (line,) = log_lines(capsys.readouterr().out)
    assert (line["event"], line["level"]) == (sections.SECTIONS_UNAVAILABLE, "WARN")
    assert (line["reason"], line["status"]) == (reason, status)


def test_a_late_answer_is_not_waited_for_and_no_passage_asks_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    hold = threading.Event()
    reader = Reader(SectionsAnswer(200, [ReadSection("a", [A, B])]), hold)
    log = TraceLog("test", new_trace_id())
    started = time.monotonic()
    try:
        kept = sections.whole_sections(reader, fake_job(), [A], log=log, seconds=0.05)
        took = time.monotonic() - started
    finally:
        hold.set()

    assert kept == [A]
    assert took < 10
    (line,) = log_lines(capsys.readouterr().out)
    assert line["reason"] == "timeout"

    nothing = Reader(SectionsAnswer(200, []))
    assert sections.whole_sections(nothing, fake_job(), [], log=log) == []
    assert nothing.asked == []


# ---- through a job

BOOK = "019a0000-0000-7000-8000-0000000090e1"
TWIN = "019a0000-0000-7000-8000-0000000090e2"


def passage_id(number: int) -> str:
    return f"019a0000-0000-7000-8000-0000000090{number:02x}"


STATS, SKILLS, TRAITS, ACTIONS = (passage_id(number) for number in range(1, 5))
OTHERS = [passage_id(number) for number in range(0x10, 0x20)]
TWINS = [passage_id(number) for number in range(0x20, 0x30)]
STAT_TEXT = "Large Giant, Chaotic Evil AC 15 HP 94 Speed 30 ft. Str 18 Dex 13 Con 20 Int 7 Wis 9 Cha 7"
TROLL = {
    STATS: (STAT_TEXT, ["Monsters A-Z", "Troll"]),
    SKILLS: ("Skills Perception +5 Senses Darkvision 60 ft. CR 5", ["Monsters A-Z", "Troll"]),
    TRAITS: ("Troll Traits Regeneration. Troll regrows limbs.", ["Monsters A-Z", "Troll", "Traits"]),
    ACTIONS: ("Troll Actions Multiattack. Troll makes three Rend attacks.", ["Monsters A-Z", "Troll", "Actions"]),
}
ASKED = "Troll regrows limbs Rend"
# What a search for the Troll ranks: near vectors for the two last pieces and the other passages, a far one for its
# statistics, which share no word with the request either.
NEAR = [1.0] + [0.0] * (embedding.DIMENSIONS - 1)
FAR = [0.0, 1.0] + [0.0] * (embedding.DIMENSIONS - 2)


def ollama(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    guidance = {embedding.query_input(query) for query in draft.GUIDANCE_QUERIES}
    vectors = [FAR if text in guidance else NEAR for text in body["input"]]
    return httpx.Response(200, json={"model": body["model"], "embeddings": vectors})


@pytest.fixture(scope="module")
def monsters() -> QdrantClient:
    """The Troll, sixteen other passages about trolls, and the same sixteen again under the book's twin."""
    client = QdrantClient(":memory:")
    index = store.PassageStore(client)
    index.ensure_collection()
    texts = {name: (BOOK, text) for name, (text, _) in TROLL.items()}
    # Each passage and its twin rank side by side, as two copies of one text do.
    for number, (name, twin) in enumerate(zip(OTHERS, TWINS, strict=True)):
        texts[name] = (BOOK, f"Troll lore, part {number}.")
        texts[twin] = (TWIN, f"Troll lore, part {number}.")
    index.upsert(
        [
            store.Point(
                name,
                FAR if name in (STATS, SKILLS) else NEAR,
                keywords.keyword_vector(text, KEY),
                OWNER,
                source,
                "rulebook",
                1,
                None,
            )
            for name, (source, text) in texts.items()
        ]
    )
    return client


def claimed(stand_in: StandIn, kind: str, text: str = ASKED) -> ClaimedJob:
    stand_in.credential = CREDENTIAL
    for name, (said, path) in TROLL.items():
        stand_in.passages[name] = StandInPassage(BOOK, said, path, 1)
    for source, names in ((BOOK, OTHERS), (TWIN, TWINS)):
        for number, name in enumerate(names):
            stand_in.passages[name] = StandInPassage(source, f"Troll lore, part {number}.", ["Lore", str(number)], 2)
    job_input = question_input(text, [tier("system", [BOOK, TWIN])])
    job_id = stand_in.offer(kind, job_input, new_trace_id(), model=model_of("azure-openai"))
    claim = JobsApi(stand_in.url, CREDENTIAL, providers=PROVIDERS).claim(UUID(job_id), new_trace_id())
    assert claim.job is not None
    return claim.job


def run(stand_in: StandIn, client: QdrantClient, job: ClaimedJob) -> None:
    @contextmanager
    def opened() -> Iterator[store.PassageStore]:
        yield store.PassageStore(client)

    embedder = embedding.Embedder("http://stand-in-ollama:11434", transport=httpx.MockTransport(ollama))
    kind = draft.DraftJob if job.kind == draft.KIND else answer.AnswerJob
    outcome = kind(JobsApi(stand_in.url, CREDENTIAL), embedder, opened, FAKE)(job, threading.Event())
    assert outcome.outcome == "done", outcome


def lines_of(capsys: pytest.CaptureFixture[str], event: str) -> list[dict[str, Any]]:
    return [line for line in log_lines(capsys.readouterr().out) if line["event"] == event]


def user_message(seen: list[list[BaseMessage]]) -> str:
    return str(next(message for message in seen[0] if isinstance(message, HumanMessage)).content)


@pytest.mark.parametrize("kind", [draft.KIND, answer.KIND])
def test_a_hit_on_a_trolls_actions_hands_the_model_its_armor_class_hit_points_and_abilities(
    stand_in: StandIn,
    monsters: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    stand_in.sections = [[STATS, SKILLS, TRAITS, ACTIONS]]
    seen: list[list[BaseMessage]] = []
    model = recording(seen)
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))
    job = claimed(stand_in, kind)

    run(stand_in, monsters, job)

    asked = user_message(seen)
    assert asked.count(STAT_TEXT) == 1
    # The whole entry, in reading order, each piece a block of its own.
    places = [asked.index(f">{escape(TROLL[name][0])}</passage>") for name in (STATS, SKILLS, TRAITS, ACTIONS)]
    assert places == sorted(places)
    assert asked[places[0] : places[3]].count("<passage ") == 3
    output = capsys.readouterr().out
    lines: list[dict[str, Any]] = [*log_lines(output)]
    done = next(line for line in lines if line["event"] == "retrieval.search_done")
    assert done["handed"] == search.LIMIT + 2
    assert done["ids"][: search.LIMIT + 2].count(STATS) == 1
    grown = next(line for line in lines if line["event"] == sections.SECTIONS_DONE)
    texts = len(STAT_TEXT) + len(TROLL[SKILLS][0])
    assert {key: grown[key] for key in ("asked", "sections", "added", "addedText", "leftOut")} == {
        "asked": search.LIMIT,
        "sections": 1,
        "added": 2,
        "addedText": texts,
        "leftOut": 0,
    }
    for said in ("Troll", "Regeneration", "AC 15", "Monsters"):
        assert said not in output
    # An added piece is cited as any passage is: the fake model cites every one it was given.
    cited = {event["passageId"] for event in every_event(stand_in, job) if event["type"] == "citation"}
    assert {STATS, SKILLS, TRAITS, ACTIONS} <= cited


def test_a_book_uploaded_twice_leaves_eight_different_passages(
    stand_in: StandIn, monsters: QdrantClient, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.sections = []
    job = claimed(stand_in, answer.KIND, "Troll lore part")

    run(stand_in, monsters, job)

    (done,) = lines_of(capsys, "retrieval.search_done")
    texts = [stand_in.passages[name].text for name in done["ids"]]
    assert len(texts) == search.LIMIT == len(set(texts))
    assert done["repeatedTexts"] > 0


@pytest.mark.parametrize("case", ["older", "down", "refused", "late"])
def test_without_the_sections_the_job_hands_over_exactly_what_its_search_found(
    stand_in: StandIn,
    monsters: QdrantClient,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    stand_in.sections = []
    run(stand_in, monsters, claimed(stand_in, answer.KIND))
    (plain,) = lines_of(capsys, "retrieval.search_done")
    stand_in.sections = None if case == "older" else [[STATS, SKILLS, TRAITS, ACTIONS]]
    if case in ("down", "refused"):
        stand_in.sections_status = 503 if case == "down" else 403
    if case == "late":
        # The stand-in lets a held-back answer go when the test ends, so the bound is no race.
        stand_in.sections_delay = 60.0

    started = time.monotonic()
    run(stand_in, monsters, claimed(stand_in, answer.KIND))
    took = time.monotonic() - started

    lines: list[dict[str, Any]] = [*log_lines(capsys.readouterr().out)]
    done = next(line for line in lines if line["event"] == "retrieval.search_done")
    assert done["ids"] == plain["ids"]
    assert STATS not in done["ids"]
    (unavailable,) = [line for line in lines if line["event"] == sections.SECTIONS_UNAVAILABLE]
    assert unavailable["status"] == {"older": 404, "down": 503, "refused": 403, "late": 0}[case]
    if case == "late":
        assert unavailable["reason"] == "timeout"
        assert took < 60
        assert sections.SECTIONS_BUDGET_SECONDS <= unavailable["sectionsSeconds"] < 60
    # The job asked for the sections of what it hands over, once.
    asked = [json.loads(item["body"])["ids"] for item in stand_in.requests if item["path"].endswith("/sections")]
    assert asked[-1] == done["ids"]


def test_a_creatures_whole_statistics_are_asked_of_a_draft_without_requiring_any_systems_fields() -> None:
    prompt = draft.DRAFT_PROMPT
    assert prompt.count("When the request is for a creature") == 1
    assert "carry over every statistic the sources give that creature" in prompt
    assert "where the game system has them" in prompt
    assert "When the request is for a creature" not in answer.SYSTEM_PROMPT


def test_pieces_an_earlier_pass_handed_over_are_neither_added_nor_paid_for() -> None:
    section = [piece("stats", "s" * 700), piece("traits", "t" * 200), piece("actions")]
    assert ids_of(sections.expand([piece("actions")], {"actions": section}, budget=300).passages) == ["actions"]
    expanded = sections.expand([piece("actions")], {"actions": section}, budget=300, held={"stats"})
    assert ids_of(expanded.passages) == ["traits", "actions"]
    assert (expanded.added_text, expanded.left_out) == (200, 0)


@pytest.mark.parametrize("length", [100, search.GUIDANCE_SECTION_BUDGET + 1])
def test_a_planned_search_hands_over_the_whole_entry_once_within_its_budget_and_no_twins_text(
    stand_in: StandIn, monsters: QdrantClient, length: int
) -> None:
    stand_in.sections = [[STATS, SKILLS, TRAITS, ACTIONS]]
    job = claimed(stand_in, draft.KIND)
    # The piece the search itself does not find: one past the budget is left out, and what was found stays.
    stand_in.passages[SKILLS] = StandInPassage(BOOK, "s" * length, TROLL[SKILLS][1], 1)
    api = JobsApi(stand_in.url, CREDENTIAL)

    @contextmanager
    def opened() -> Iterator[store.PassageStore]:
        yield store.PassageStore(monsters)

    embedder = embedding.Embedder("http://stand-in-ollama:11434", transport=httpx.MockTransport(ollama))
    # The draft's own search gave the statistics and the first part of the lore.
    found = search.Sources(
        [
            search.Handed(STATS, "system", 1, STAT_TEXT, TROLL[STATS][1]),
            search.Handed(OTHERS[0], "system", 2, "Troll lore, part 0.", ["Lore", "0"]),
        ]
    )

    sources = search.find_guidance(
        job,
        search.question_input(job.input),
        ASKED,
        found,
        embedder=embedder,
        stores=opened,
        reader=api,
        log=TraceLog("test", job.trace_id),
        section_reader=api,
    )

    handed = [item.passage_id for item in sources.passages]
    assert handed[:2] == [STATS, OTHERS[0]]
    # A section is completed whole or not at all, and what the search itself found stays either way.
    whole = length <= search.GUIDANCE_SECTION_BUDGET
    assert ({SKILLS, TRAITS, ACTIONS} <= set(handed)) is whole
    assert {TRAITS, ACTIONS} & set(handed)
    assert (SKILLS in handed) is whole
    assert len(handed) == len(set(handed))
    texts = [item.text for item in sources.passages]
    assert len(texts) == len(set(texts))


# ---- the further passes


def test_a_pass_that_looks_deeper_takes_its_first_passages_then_those_that_fit_up_to_its_most() -> None:
    texts = {"a": "one", "b": "two", "twin": "TWO", "c": "three", "d": "dragon", "e": "dragon too", "f": "dragons"}
    by_tier = {"campaign": ["c", "d"], "system": ["a", "b", "twin", "held", "c2", "d2", "e", "f"]}
    read = [piece(name, text) for name, text in texts.items()] + [piece("c2", "four"), piece("d2", "dragon three")]
    held = [search.Handed("held", "system", 1, "dragon of before", [])]
    ranked = [search.TierRanking(name, [(one, 1.0) for one in ids]) for name, ids in by_tier.items()]

    def kept(sure: int, most: int) -> list[str]:
        deeper = search.Deeper(lambda item: "dragon" in item.text, sure=sure, most=most)
        return ids_of(search._deeper(ranked, read, held, deeper))

    assert kept(0, 8) == ["d", "held", "d2", "e", "f"]
    # One handed over before fills its place, a repeated text fills none, and each tier has its own count.
    assert kept(0, 2) == ["d", "held", "d2"]
    assert kept(3, 4) == ["c", "d", "a", "b", "held", "d2"]
    assert kept(2, 2) == ["c", "d", "a", "b"]
    assert kept(0, 0) == []


@pytest.mark.parametrize("kind", [draft.KIND, answer.KIND])
def test_a_name_is_searched_alone_and_only_a_passage_that_holds_it_joins_with_its_whole_entry(
    stand_in: StandIn, monsters: QdrantClient, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    job = claimed(stand_in, kind, "Lore")

    @contextmanager
    def opened() -> Iterator[store.PassageStore]:
        yield store.PassageStore(monsters)

    embedder = embedding.Embedder("http://stand-in-ollama:11434", transport=httpx.MockTransport(ollama))
    kind_of = draft.DraftJob if kind == draft.KIND else answer.AnswerJob

    def handed(*names: str) -> list[str]:
        planned = plan.SearchPlan(names)
        handler = kind_of(JobsApi(stand_in.url, CREDENTIAL), embedder, opened, FAKE, plan=planned)
        sources = handler.sources(job, search.question_input(job.input), TraceLog("test", job.trace_id))
        return [item.passage_id for item in sources.passages]

    stand_in.sections = []
    before = handed()
    assert len(before) == len(set(before))
    # No passage holds this name: the ones nearest to it are not handed over in its place.
    assert handed("Beholder") == before
    stand_in.sections = [[STATS, SKILLS, TRAITS, ACTIONS]]
    capsys.readouterr()
    after = handed("Perception")
    # A draft's first passes hand over the piece that holds the name: its search still brings the rest of the entry.
    assert {STATS, SKILLS, TRAITS, ACTIONS} <= set(after)
    assert len(after) == len(set(after))
    assert "Perception" not in capsys.readouterr().out


def test_an_answer_starts_no_name_search_past_its_time_and_one_that_fails_leaves_the_answer(
    stand_in: StandIn, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tried: list[str] = []

    def failing(_job: ClaimedJob, _checked: Any, query: str, _found: Any, **_options: Any) -> search.Sources:
        tried.append(query)
        raise search.SearchFailed(search.STORE_UNAVAILABLE, retry=True)

    first = search.Sources([search.Handed(STATS, "system", 1, STAT_TEXT, TROLL[STATS][1])])
    monkeypatch.setattr(search, "find_sources", lambda *_a, **_k: first)
    monkeypatch.setattr(search, "find_guidance", failing)
    job = claimed(stand_in, answer.KIND)
    embedder = embedding.Embedder("http://stand-in-ollama:11434", transport=httpx.MockTransport(ollama))
    planned = plan.SearchPlan(("Ogre", "Ettin"))
    handler = answer.AnswerJob(JobsApi(stand_in.url, CREDENTIAL), embedder, _no_store, FAKE, plan=planned)
    checked = search.question_input(job.input)

    assert handler.sources(job, checked, TraceLog("test", job.trace_id)) == first
    assert tried == ["Ogre"]
    (line,) = lines_of(capsys, answer.NAMES_UNAVAILABLE)
    assert (line["code"], line["retry"]) == (search.STORE_UNAVAILABLE, True)

    tried.clear()
    monkeypatch.setattr(answer, "NAMES_SECONDS", -1.0)
    assert handler.sources(job, checked, TraceLog("test", job.trace_id)) == first
    assert tried == []


def _no_store() -> Any:
    raise AssertionError("no search is expected here")
