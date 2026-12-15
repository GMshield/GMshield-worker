"""Story 2.3: finding the passages that answer a question. Every row of the story's I/O matrix, asserted on the ids
handed over, with Qdrant's local mode (`QdrantClient(":memory:")`), the real embeddinggemma vectors recorded in
`fixtures/retrieval` (an unrecorded input fails the test) and the backend's stand-in serving passages by id. A spy on
the Qdrant client proves the owner and source filters are on every query. No model is called."""

from __future__ import annotations

import base64
import dataclasses
import itertools
import json
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest
from qdrant_client import QdrantClient, models

from gmshield_worker.backend.client import (
    ClaimedJob,
    JobsApi,
    Outcome,
    PassagesAnswer,
    ReadPassage,
    ReadRecord,
    RecordField,
    RecordsAnswer,
    TermsAnswer,
)
from gmshield_worker.lanes import question
from gmshield_worker.lanes import search as lane_search
from gmshield_worker.log import TraceLog, new_trace_id
from gmshield_worker.retrieval import embedding, keywords, search, store
from gmshield_worker.settings import IndexSettings
from tests import retrieval_fixtures
from tests.conftest import StandIn, StandInPassage, StandInRecord, log_lines

CREDENTIAL = "w" * 64
KEY = bytes(range(32))
OWNER = "0195a3c0-0000-7000-8000-0000000000aa"
OTHER_OWNER = "0195a3c0-0000-7000-8000-0000000000ab"
SRD = "0195a3c0-0000-7000-8000-0000000000e1"  # the English SRD passages' source
PT = "0195a3c0-0000-7000-8000-0000000000e2"  # the Portuguese passages' source
OUTSIDE = "0195a3c0-0000-7000-8000-0000000000e3"  # the owner's source that no tier holds
NEW = "0195a3c0-0000-7000-8000-0000000000e4"  # a just-accepted version, none of its points indexed
NEW_SYSTEM = "0195a3c0-0000-7000-8000-0000000000e5"  # a just-accepted system version, none of its points indexed
# A wordy phrasing of the Tarrasque question (the ranking test's third).
WORDY_TARRASQUE = "Tarrasque armor class and challenge rating of the creature in this class of rules"

PASSAGES = retrieval_fixtures.passages()
BY_KEY = {item.key: item for item in PASSAGES}
QUESTIONS = {item.key: item for item in retrieval_fixtures.questions()}


class Spy:
    """The local client, recording every `query_points` call's arguments."""

    def __init__(self, client: QdrantClient) -> None:
        self.client = client
        self.queries: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    def query_points(self, collection: str, **arguments: Any) -> Any:
        self.queries.append(arguments)
        return self.client.query_points(collection, **arguments)


@dataclass
class Library:
    """Every fixture passage indexed for the owner (SRD and Portuguese sources), plus copies that are out of every
    scope: the same vectors under another owner, and under a source of the owner that no tier holds."""

    spy: Spy
    outside_ids: set[str] = field(default_factory=set)


def library() -> Library:
    client = QdrantClient(":memory:")
    passages = store.PassageStore(client)
    passages.ensure_collection()
    vectors = retrieval_fixtures.RecordedOllama().embedder().embed([(item.section, item.text) for item in PASSAGES])
    points: list[store.Point] = []
    outside: set[str] = set()
    for item, vector in zip(PASSAGES, vectors, strict=True):
        sparse = keywords.keyword_vector(item.keywords, KEY)
        source = SRD if item.srd else PT
        points.append(store.Point(item.passage_id, vector.vector, sparse, OWNER, source, "rulebook", item.page, None))
        for owner, copy_source in ((OTHER_OWNER, source), (OWNER, OUTSIDE)):
            copy_id = str(uuid.uuid4())
            outside.add(copy_id)
            points.append(store.Point(copy_id, vector.vector, sparse, owner, copy_source, "rulebook", item.page, None))
    passages.upsert(points)
    return Library(Spy(client), outside)


@pytest.fixture(scope="module")
def indexed() -> Library:
    return library()


@contextmanager
def local(spy: Spy) -> Iterator[store.PassageStore]:
    yield store.PassageStore(spy)  # type: ignore[arg-type]


def serve_fixtures(stand_in: StandIn) -> None:
    """The backend holds every fixture passage, and the out-of-scope copies are of sources no tier holds."""
    stand_in.credential = CREDENTIAL
    for item in PASSAGES:
        stand_in.passages[item.passage_id] = StandInPassage(
            SRD if item.srd else PT, item.text, item.section_path, item.page
        )


def tier(name: str, sources: list[str], pending: list[str] | None = None) -> dict[str, Any]:
    return {"tier": name, "sources": sources, "pending": pending or []}


def question_input(text: str, tiers: list[dict[str, Any]]) -> dict[str, Any]:
    return {"question": text, "owner": OWNER, "tiers": tiers, "tokenKey": base64.b64encode(KEY).decode()}


def claim(stand_in: StandIn, job_input: dict[str, Any]) -> ClaimedJob:
    job_id = stand_in.offer(question.KIND, job_input, new_trace_id())
    answer = JobsApi(stand_in.url, CREDENTIAL).claim(UUID(job_id), new_trace_id())
    assert answer.job is not None
    return answer.job


@dataclass
class Run:
    outcome: Outcome
    job: ClaimedJob

    @property
    def ids(self) -> list[str]:
        assert self.outcome.outcome == "done", self.outcome
        assert self.outcome.result is not None
        return list(self.outcome.result["ids"])


def ask(
    stand_in: StandIn,
    lib: Library,
    text: str,
    tiers: list[dict[str, Any]],
    ollama: retrieval_fixtures.RecordedOllama | None = None,
) -> Run:
    """The `test.question` handler over the claim of a job with this question input."""
    job = claim(stand_in, question_input(text, tiers))
    handler = question.QuestionProbe(
        JobsApi(stand_in.url, CREDENTIAL),
        (ollama or retrieval_fixtures.RecordedOllama()).embedder(),
        lambda: local(lib.spy),
    )
    return Run(handler(job, threading.Event()), job)


def find(stand_in: StandIn, lib: Library, text: str, tiers: list[dict[str, Any]]) -> list[search.Handed]:
    """`find_passages` itself, for what the result's ids do not show (tiers, texts)."""
    job = claim(stand_in, question_input(text, tiers))
    return search.find_passages(
        job,
        search.question_input(job.input),
        embedder=retrieval_fixtures.RecordedOllama().embedder(),
        stores=lambda: local(lib.spy),
        reader=JobsApi(stand_in.url, CREDENTIAL),
        log=TraceLog("test", job.trace_id),
    )


def passages_requests(stand_in: StandIn) -> list[list[str]]:
    return [json.loads(item["body"])["ids"] for item in stand_in.requests if item["path"].endswith("/passages")]


def assert_read_once(stand_in: StandIn, ids: list[str]) -> None:
    """One read of the ranked candidates' texts (at most `search.CANDIDATES` a tier), what was handed over among them
    in their order."""
    reads = passages_requests(stand_in)
    assert len(reads) == 1
    handed = set(ids)
    assert [item for item in reads[0] if item in handed] == ids


def assert_filtered(query: dict[str, Any], sources: list[str]) -> None:
    """The owner and the tier's sources filter the query and each of its prefetches."""
    expected = models.Filter(
        must=[
            models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
            models.FieldCondition(key="source", match=models.MatchAny(any=sources)),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type")),
        ]
    )
    assert query["query_filter"] == expected
    assert query["prefetch"]
    assert all(prefetch.filter == expected for prefetch in query["prefetch"])
    assert [prefetch.using for prefetch in query["prefetch"]] == ["dense", "sparse"]
    assert all(prefetch.limit == 40 for prefetch in query["prefetch"])
    assert query["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert query["limit"] == search.CANDIDATES == 24


# --- the matrix


@pytest.mark.parametrize("key", [key for key, item in QUESTIONS.items() if item.case == "pt-en"])
def test_a_portuguese_question_finds_its_english_passage(stand_in: StandIn, indexed: Library, key: str) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS[key]

    ids = ask(stand_in, indexed, asked.question, [tier("system", [SRD, PT])]).ids

    expected = BY_KEY[asked.expected].passage_id
    assert expected in ids
    assert ids.index(expected) < 3
    assert BY_KEY[asked.expected].language == "en"


@pytest.mark.parametrize("key", [key for key, item in QUESTIONS.items() if item.case == "en-pt"])
def test_an_english_question_finds_its_portuguese_passage(stand_in: StandIn, indexed: Library, key: str) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS[key]

    ids = ask(stand_in, indexed, asked.question, [tier("system", [SRD, PT])]).ids

    expected = BY_KEY[asked.expected].passage_id
    assert expected in ids
    assert ids.index(expected) < 3
    assert BY_KEY[asked.expected].language == "pt-BR"


def test_an_exact_name_ranks_its_passage_in_the_top_three_among_passages_about_swords(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    swords = [item for item in PASSAGES if "sword" in item.text.lower() or "Sword" in item.title]
    assert len(swords) >= 5

    ids = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("system", [SRD])]).ids

    assert ids.index(BY_KEY["srd-vorpal-sword"].passage_id) < 3


def test_another_owners_passages_and_a_source_out_of_the_tiers_are_never_handed_over(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    for asked in QUESTIONS.values():
        ids = ask(stand_in, indexed, asked.question, [tier("campaign", [PT]), tier("system", [SRD])]).ids
        assert ids
        assert indexed.outside_ids.isdisjoint(ids)
        assert all(item in stand_in.passages for item in ids)

    # Every query filtered on the owner and on its tier's sources, two per question.
    queries = indexed.spy.queries[before:]
    assert len(queries) == 2 * len(QUESTIONS)
    for index, query in enumerate(queries):
        assert_filtered(query, [PT] if index % 2 == 0 else [SRD])


def test_with_matches_in_both_tiers_the_campaign_tiers_ids_come_first_each_labelled(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)

    handed = find(
        stand_in, indexed, QUESTIONS["q-pt-exhaustion"].question, [tier("campaign", [PT]), tier("system", [SRD])]
    )

    tiers = [item.tier for item in handed]
    assert "campaign" in tiers
    assert "system" in tiers
    assert tiers == sorted(tiers)  # "campaign" < "system": every campaign id first
    by_id = {item.passage_id: item for item in PASSAGES}
    for item in handed:
        assert by_id[item.passage_id].srd is (item.tier == "system")
        assert item.text == by_id[item.passage_id].text
        assert item.section_path == by_id[item.passage_id].section_path
        assert item.page == by_id[item.passage_id].page
    assert BY_KEY["pt-coroa"].passage_id in [item.passage_id for item in handed if item.tier == "campaign"]
    assert BY_KEY["srd-exhaustion"].passage_id in [item.passage_id for item in handed if item.tier == "system"]
    # One call fetched the text of every found id, in rank order.
    assert_read_once(stand_in, [item.passage_id for item in handed])
    assert "Exhaustion" not in repr(handed)


def test_the_other_tier_is_searched_on_its_own_sources_and_its_passages_are_handed_over_labelled_other(
    stand_in: StandIn, indexed: Library
) -> None:
    # Story 3.5 (backend contract 1.13.0): three tiers in order, the backend working out which sources each holds.
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    handed = find(
        stand_in,
        indexed,
        QUESTIONS["q-pt-exhaustion"].question,
        [tier("campaign", [PT]), tier("system", []), tier("other", [SRD])],
    )

    tiers = [item.tier for item in handed]
    assert "campaign" in tiers
    assert "other" in tiers
    assert "system" not in tiers
    # In tier order (campaign, system, other), never alphabetical: every campaign id first.
    assert tiers == sorted(tiers, key=search.TIERS.index)
    by_id = {item.passage_id: item for item in PASSAGES}
    assert all(by_id[item.passage_id].srd is (item.tier == "other") for item in handed)
    assert BY_KEY["srd-exhaustion"].passage_id in [item.passage_id for item in handed if item.tier == "other"]
    # The system tier has no source: no query; the campaign's and the other tier's queries, each on its own sources.
    queries = indexed.spy.queries[before:]
    assert len(queries) == 2
    assert_filtered(queries[0], [PT])
    assert_filtered(queries[1], [SRD])


def test_with_the_other_tier_empty_nothing_of_it_is_queried_or_handed_over(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    handed = find(
        stand_in,
        indexed,
        QUESTIONS["q-pt-exhaustion"].question,
        [tier("campaign", [PT]), tier("system", []), tier("other", [])],
    )

    assert {item.tier for item in handed} == {"campaign"}
    assert len(indexed.spy.queries[before:]) == 1


def test_a_pending_passage_past_the_first_100_that_names_a_word_of_the_question_is_handed_over(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)
    pending = [str(uuid.uuid4()) for _ in range(150)]
    for index, passage_id in enumerate(pending):
        stand_in.passages[passage_id] = StandInPassage(NEW, f"Página de enchimento número {index}.", ["Notas"], 1)
    taverna = BY_KEY["pt-taverna"]
    stand_in.passages[pending[10]] = StandInPassage(NEW, taverna.text, taverna.section_path, taverna.page)
    # Matrix row "Big pending tier": a better match after the first 100, in the second page.
    stand_in.passages[pending[120]] = StandInPassage(NEW, "Osvaldo Brandão é quem é Osvaldo Brandão.", ["Notas"], 2)
    before = len(indexed.spy.queries)

    run = ask(stand_in, indexed, QUESTIONS["q-pending"].question, [tier("campaign", [SRD, NEW], pending)])

    assert pending[10] in run.ids
    assert pending[120] in run.ids
    fetched = passages_requests(stand_in)
    # Two pages of at most 100 ids (read at once, in either order), then the found ids' text.
    assert sorted(fetched[:2], key=len, reverse=True) == [pending[:100], pending[100:]]
    assert [item for item in fetched[2] if item in run.ids] == run.ids
    assert len(fetched[2]) <= search.CANDIDATES
    assert len(fetched) == 3
    # The sources still went to Qdrant, the new one included.
    assert len(indexed.spy.queries) == before + 1
    assert_filtered(indexed.spy.queries[-1], [SRD, NEW])
    lines = log_lines(capsys.readouterr().out)
    assert not [line for line in lines if line["event"] == "retrieval.pending_skipped"]
    done = [line for line in lines if line["event"] == "retrieval.search_done"]
    assert (done[0]["pendingFetched"], done[0]["pendingSkipped"]) == (150, 0)
    assert {"embedSeconds", "searchSeconds", "pendingSeconds", "rankSeconds", "readSeconds"} <= set(done[0])
    for name in ("pendingSeconds", "rankSeconds"):
        spent = done[0][name]
        assert isinstance(spent, float)
        assert spent >= 0


def test_a_pending_passage_sharing_only_a_rare_name_comes_before_those_sharing_many_common_words(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    # "Who sells information about the smugglers at the harbour, and for how much?"
    asked = QUESTIONS["q-en-tavern"].question
    pending = [str(uuid.uuid4()) for _ in range(41)]
    for index, passage_id in enumerate(pending[:40]):
        text = f"At the harbour market, who sells information about prices, and for how much? Note {index}."
        stand_in.passages[passage_id] = StandInPassage(NEW, text, ["Notas"], 1)
    # Last in input order, sharing one token where the others share eleven: counting put it last.
    stand_in.passages[pending[40]] = StandInPassage(NEW, "Os smugglers do cais.", ["Notas"], 2)

    # NEW has no point in Qdrant: the pending ranking alone decides the order.
    run = ask(stand_in, indexed, asked, [tier("campaign", [NEW], pending)])

    assert run.ids[0] == pending[40]
    assert run.ids[1:] == pending[: search.LIMIT - 1]


def test_rarity_counts_the_pending_passages_of_both_tiers(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-en-tavern"].question
    harbour, smugglers = str(uuid.uuid4()), str(uuid.uuid4())
    stand_in.passages[harbour] = StandInPassage(NEW, "O harbour velho.", ["Notas"], 1)
    stand_in.passages[smugglers] = StandInPassage(NEW, "Os smugglers do cais.", ["Notas"], 1)
    system = [str(uuid.uuid4()) for _ in range(20)]
    for index, passage_id in enumerate(system):
        stand_in.passages[passage_id] = StandInPassage(NEW_SYSTEM, f"The harbour, page {index}.", ["Rules"], 1)

    run = ask(
        stand_in,
        indexed,
        asked,
        [tier("campaign", [NEW], [harbour, smugglers]), tier("system", [NEW_SYSTEM], system)],
    )

    # In the campaign tier alone each token is in one passage, a tie that input order would break for "harbour".
    # Across both tiers (N = 22) "harbour" is in 21 and "smugglers" in 1: "smugglers" goes first.
    assert run.ids[:2] == [smugglers, harbour]
    assert run.ids[2:] == system[: search.LIMIT]


def test_the_pending_ids_past_the_cap_are_skipped_and_logged_as_a_count(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_fixtures(stand_in)
    monkeypatch.setattr(search, "MAX_PENDING", 120)
    pending = [str(uuid.uuid4()) for _ in range(150)]
    for index, passage_id in enumerate(pending):
        stand_in.passages[passage_id] = StandInPassage(NEW, f"Página de enchimento número {index}.", ["Notas"], 1)
    # The best match, past the cap: never fetched, never handed over.
    stand_in.passages[pending[130]] = StandInPassage(NEW, "Osvaldo Brandão é quem é Osvaldo Brandão.", ["Notas"], 2)

    run = ask(stand_in, indexed, QUESTIONS["q-pending"].question, [tier("campaign", [SRD, NEW], pending)])

    assert pending[130] not in run.ids
    fetched = passages_requests(stand_in)
    assert sorted(fetched[:2], key=len, reverse=True) == [pending[:100], pending[100:120]]
    lines = log_lines(capsys.readouterr().out)
    skipped = [line for line in lines if line["event"] == "retrieval.pending_skipped"]
    assert [(line["tier"], line["skipped"]) for line in skipped] == [("campaign", 30)]
    done = [line for line in lines if line["event"] == "retrieval.search_done"]
    assert (done[0]["pendingFetched"], done[0]["pendingSkipped"]) == (120, 30)
    assert search.MAX_PENDING == 120
    monkeypatch.undo()
    assert (search.MAX_PENDING, search.PAGE, search.PARALLEL, search.PENDING_BUDGET_SECONDS) == (5000, 100, 8, 1.5)


def test_a_spent_budget_starts_no_page_and_every_unread_id_is_logged_as_skipped(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_fixtures(stand_in)
    monkeypatch.setattr(search, "PENDING_BUDGET_SECONDS", 0.0)
    pending = [str(uuid.uuid4()) for _ in range(150)]
    for index, passage_id in enumerate(pending):
        stand_in.passages[passage_id] = StandInPassage(NEW, f"Página de enchimento número {index}.", ["Notas"], 1)

    run = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("system", [SRD], pending)])

    # The search still answers from Qdrant; no pending page was read.
    assert run.ids
    assert_read_once(stand_in, run.ids)
    lines = log_lines(capsys.readouterr().out)
    skipped = [line for line in lines if line["event"] == "retrieval.pending_skipped"]
    assert [(line["tier"], line["skipped"]) for line in skipped] == [("system", 150)]
    done = [line for line in lines if line["event"] == "retrieval.search_done"]
    assert (done[0]["pendingFetched"], done[0]["pendingSkipped"]) == (0, 150)


def test_both_tiers_pending_pages_are_read_in_turns_and_each_tier_keeps_its_matches(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_fixtures(stand_in)
    # One page at a time, so the order the stand-in sees is the order the pages started.
    monkeypatch.setattr(search, "PARALLEL", 1)
    campaign = [str(uuid.uuid4()) for _ in range(150)]
    system = [str(uuid.uuid4()) for _ in range(250)]
    for index, passage_id in enumerate(campaign):
        stand_in.passages[passage_id] = StandInPassage(NEW, f"Página de enchimento número {index}.", ["Notas"], 1)
    for index, passage_id in enumerate(system):
        stand_in.passages[passage_id] = StandInPassage(SRD, f"Página de enchimento número {index}.", ["Notas"], 1)
    stand_in.passages[campaign[120]] = StandInPassage(NEW, "Osvaldo Brandão é quem é Osvaldo Brandão.", ["Notas"], 2)
    stand_in.passages[system[220]] = StandInPassage(SRD, "Osvaldo Brandão, de novo Osvaldo Brandão.", ["Notas"], 3)

    handed = find(
        stand_in,
        indexed,
        QUESTIONS["q-pending"].question,
        [tier("campaign", [NEW], campaign), tier("system", [SRD], system)],
    )

    # Matrix row "Both tiers pending": campaign, system, campaign, system, then the rest of the longer one.
    fetched = passages_requests(stand_in)
    assert fetched[:5] == [campaign[:100], system[:100], campaign[100:], system[100:200], system[200:]]
    by_id = {item.passage_id: item.tier for item in handed}
    assert (by_id[campaign[120]], by_id[system[220]]) == ("campaign", "system")
    lines = log_lines(capsys.readouterr().out)
    assert not [line for line in lines if line["event"] == "retrieval.pending_skipped"]
    done = [line for line in lines if line["event"] == "retrieval.search_done"]
    assert (done[0]["pendingFetched"], done[0]["pendingSkipped"]) == (400, 0)


# The paging tests compare no token: what they read is ranked nowhere.
NO_TERMS: frozenset[str] = frozenset()


class PageReader:
    """Serves any id as a passage of its tier (`tiers`, else `default`), recording each call's ids in the order they
    started. The first calls, as many as `gate` (a barrier) has parties, wait at it, and a call whose page is in `hold`
    waits for `release` before it answers."""

    def __init__(
        self,
        default: str = "system",
        tiers: dict[str, str] | None = None,
        refuse_page: int | None = None,
        gate: threading.Barrier | None = None,
        hold: tuple[list[str], ...] = (),
    ) -> None:
        self.default = default
        self.tiers = tiers or {}
        self.refuse_page = refuse_page
        self.gate = gate
        self.hold = [list(page) for page in hold]
        self.release = threading.Event()
        self.calls: list[list[str]] = []
        self.running = 0
        self.most = 0
        self.lock = threading.Lock()

    def passages(self, job: ClaimedJob, ids: list[str]) -> PassagesAnswer:
        with self.lock:
            self.calls.append(list(ids))
            page = len(self.calls) - 1
            self.running += 1
            self.most = max(self.most, self.running)
        try:
            if self.gate is not None and page < self.gate.parties:
                self.gate.wait(timeout=5)
            if ids in self.hold:
                self.release.wait(timeout=5)
            if self.refuse_page is not None and page == self.refuse_page:
                return PassagesAnswer(403, code="scope.passage_refused")
            return PassagesAnswer(
                200, passages=[ReadPassage(item, self.tiers.get(item, self.default), 1, item, []) for item in ids]
            )
        finally:
            with self.lock:
                self.running -= 1


def fake_job() -> ClaimedJob:
    return ClaimedJob(
        job_id=uuid.uuid4(),
        claim_id=uuid.uuid4(),
        attempt=1,
        renew_at=datetime.now(UTC),
        lapses_at=datetime.now(UTC),
        kind=question.KIND,
        input={},
        trace_id=new_trace_id(),
        grant="g" * 43,
    )


def stepping_clock(step: float) -> Callable[[], float]:
    """A clock for one page at a time (`parallel=1`): the first reading (the deadline's start) is 0, then each pair of
    readings, a page's start check and the wait after it, reads `step` more. The deadline is only ever passed at a
    start check, while no page runs."""
    readings = itertools.count()

    def now() -> float:
        return ((next(readings) + 1) // 2) * step

    return now


def test_pending_passages_are_read_in_pages_of_100_exactly_8_at_a_time_in_input_order() -> None:
    ids = [str(uuid.uuid4()) for _ in range(1050)]
    # The first eight calls only go on once all eight run at once: fewer in parallel breaks the barrier.
    gate = threading.Barrier(8)
    reader = PageReader(gate=gate)

    read = search.read_pending(reader, fake_job(), [("system", ids)], terms=NO_TERMS, clock=lambda: 0.0)

    assert [item.passage_id for item in read["system"].passages] == ids
    assert read["system"].unread == 0
    assert sorted(reader.calls) == sorted(ids[start : start + 100] for start in range(0, 1050, 100))
    assert reader.most == 8


def test_the_tiers_pages_are_started_in_turns_then_the_rest_of_the_longer_tier() -> None:
    campaign = [str(uuid.uuid4()) for _ in range(250)]
    system = [str(uuid.uuid4()) for _ in range(450)]
    reader = PageReader(tiers=dict.fromkeys(campaign, "campaign"))

    read = search.read_pending(
        reader, fake_job(), [("campaign", campaign), ("system", system)], terms=NO_TERMS, clock=lambda: 0.0, parallel=1
    )

    assert reader.calls == [
        campaign[:100],
        system[:100],
        campaign[100:200],
        system[100:200],
        campaign[200:],
        system[200:300],
        system[300:400],
        system[400:],
    ]
    assert [item.passage_id for item in read["campaign"].passages] == campaign
    assert [item.passage_id for item in read["system"].passages] == system
    assert (read["campaign"].unread, read["system"].unread) == (0, 0)


def test_three_tiers_pages_are_started_in_turns_campaign_system_other_then_the_rest() -> None:
    campaign = [str(uuid.uuid4()) for _ in range(150)]
    system = [str(uuid.uuid4()) for _ in range(250)]
    other = [str(uuid.uuid4()) for _ in range(120)]
    reader = PageReader(tiers={**dict.fromkeys(campaign, "campaign"), **dict.fromkeys(other, "other")})

    read = search.read_pending(
        reader,
        fake_job(),
        [("campaign", campaign), ("system", system), ("other", other)],
        terms=NO_TERMS,
        clock=lambda: 0.0,
        parallel=1,
    )

    assert reader.calls == [
        campaign[:100],
        system[:100],
        other[:100],
        campaign[100:],
        system[100:200],
        other[100:],
        system[200:],
    ]
    assert [item.passage_id for item in read["other"].passages] == other
    assert (read["campaign"].unread, read["system"].unread, read["other"].unread) == (0, 0, 0)


def test_the_tiers_constant_is_campaign_system_other() -> None:
    assert search.TIERS == ("campaign", "system", "other")


def test_one_deadline_for_both_tiers_and_no_page_starts_after_it() -> None:
    campaign = [str(uuid.uuid4()) for _ in range(1000)]
    system = [str(uuid.uuid4()) for _ in range(3142)]
    reader = PageReader(tiers=dict.fromkeys(campaign, "campaign"))

    # Pages start at 0.5, 1.0 and 1.5 s past the deadline's start: with 2 s, three start, the fourth check is at 2 s.
    read = search.read_pending(
        reader,
        fake_job(),
        [("campaign", campaign), ("system", system)],
        terms=NO_TERMS,
        clock=stepping_clock(0.5),
        budget=2.0,
        parallel=1,
    )

    # Matrix row "Both tiers pending": three pages in all, not three per tier.
    assert reader.calls == [campaign[:100], system[:100], campaign[100:200]]
    assert [item.passage_id for item in read["campaign"].passages] == campaign[:200]
    assert [item.passage_id for item in read["system"].passages] == system[:100]
    assert (read["campaign"].unread, read["system"].unread) == (800, 3042)


def test_a_page_not_back_by_the_deadline_is_dropped_and_not_waited_for() -> None:
    campaign = [str(uuid.uuid4()) for _ in range(200)]
    system = [str(uuid.uuid4()) for _ in range(300)]
    # The system tier's second page answers only once released, long after the deadline.
    reader = PageReader(tiers=dict.fromkeys(campaign, "campaign"), hold=(system[100:200],))
    started = time.monotonic()
    try:
        read = search.read_pending(
            reader, fake_job(), [("campaign", campaign), ("system", system)], terms=NO_TERMS, budget=0.5
        )
        spent = time.monotonic() - started
    finally:
        reader.release.set()

    assert spent < 3.0  # the held page waits up to 5 s: it was not waited for
    assert system[100:200] in reader.calls
    assert [item.passage_id for item in read["campaign"].passages] == campaign
    assert [item.passage_id for item in read["system"].passages] == system[:100] + system[200:]
    assert (read["campaign"].unread, read["system"].unread) == (0, 100)


def test_a_page_that_fails_after_the_deadline_is_dropped_and_its_ids_are_skipped() -> None:
    ids = [str(uuid.uuid4()) for _ in range(200)]
    # One page at a time: the second page is refused, and the clock passes the deadline only once it has answered.
    reader = PageReader(refuse_page=1)
    readings = itertools.count()

    def clock() -> float:
        if next(readings) < 4:  # the deadline's start, then the first page's start check and wait, the second's start
            return 0.0
        time.sleep(0.2)  # the refusal is back well before this reading
        return 5.0

    read = search.read_pending(
        reader, fake_job(), [("system", ids)], terms=NO_TERMS, clock=clock, budget=1.5, parallel=1
    )

    assert reader.calls == [ids[:100], ids[100:]]
    assert [item.passage_id for item in read["system"].passages] == ids[:100]
    assert read["system"].unread == 100


def test_a_refused_page_fails_the_whole_read_with_the_backends_code() -> None:
    ids = [str(uuid.uuid4()) for _ in range(500)]

    with pytest.raises(search.SearchFailed) as failed:
        search.read_pending(PageReader(refuse_page=2), fake_job(), [("system", ids)], terms=NO_TERMS, clock=lambda: 0.0)

    assert (failed.value.code, failed.value.retry) == ("scope.passage_refused", False)
    with pytest.raises(search.SearchFailed) as other_tier:
        search.read_pending(
            PageReader(default="campaign"), fake_job(), [("system", ids)], terms=NO_TERMS, clock=lambda: 0.0
        )
    assert (other_tier.value.code, other_tier.value.retry) == ("retrieval.passages_unavailable", True)


def test_an_id_found_both_in_qdrant_and_pending_ranks_above_where_either_list_alone_puts_it(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-pt-fireball"].question
    feiticeira, taverna = BY_KEY["pt-feiticeira"].passage_id, BY_KEY["pt-taverna"].passage_id
    alone = ask(stand_in, indexed, asked, [tier("campaign", [PT])]).ids
    # Both share the same one token with the question ("de"): they tie, and the pending ranking keeps their input order.
    terms = search.question_terms(asked)
    for passage_id in (taverna, feiticeira):
        assert terms.intersection(keywords.tokens(stand_in.passages[passage_id].text)) == {"de"}

    # The source is being indexed again: its passages are pending and already in Qdrant.
    fused = ask(stand_in, indexed, asked, [tier("campaign", [PT], [taverna, feiticeira])]).ids

    assert alone.index(feiticeira) == 1  # second in Qdrant alone, second in the pending ranking
    assert taverna not in alone
    assert fused[0] == feiticeira
    assert fused.count(feiticeira) == 1


def test_a_question_with_no_keyword_token_reads_no_pending_passage(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    recorded = retrieval_fixtures.recorded()
    # "—?" has no word token; it borrows a recorded question's vector, so only its keyword vector is empty.
    vectors = {**recorded, embedding.query_input("—?"): recorded[embedding.query_input(QUESTIONS["q-vorpal"].question)]}
    pending = [BY_KEY["srd-vorpal-sword"].passage_id, BY_KEY["srd-exhaustion"].passage_id]

    run = ask(stand_in, indexed, "—?", [tier("system", [SRD], pending)], retrieval_fixtures.RecordedOllama(vectors))

    assert run.ids
    assert_read_once(stand_in, run.ids)  # only the found ids' text, no pending read
    assert [prefetch.using for prefetch in indexed.spy.queries[-1]["prefetch"]] == ["dense"]


def test_an_empty_scope_answers_an_empty_list_with_no_query_and_no_passages_call(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    ollama = retrieval_fixtures.RecordedOllama()
    before = len(indexed.spy.queries)

    run = ask(stand_in, indexed, "Qualquer coisa?", [tier("campaign", []), tier("system", [])], ollama)

    assert run.outcome == Outcome.done({"ids": []})
    assert len(indexed.spy.queries) == before
    assert passages_requests(stand_in) == []
    assert ollama.calls == []  # not even the question is embedded


def test_a_tier_with_no_source_issues_no_query(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    run = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("campaign", []), tier("system", [SRD])])

    assert run.ids
    assert len(indexed.spy.queries) == before + 1
    assert_filtered(indexed.spy.queries[-1], [SRD])


def test_the_sparse_prefetch_queries_each_distinct_question_token_once(stand_in: StandIn, indexed: Library) -> None:
    # "de" is three times in the question: its query value is still 1 (the passage side carries the BM25 weights).
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-pt-fireball"].question
    assert keywords.tokens(asked).count("de") == 3

    ask(stand_in, indexed, asked, [tier("system", [SRD, PT])])

    [sparse] = [prefetch for prefetch in indexed.spy.queries[-1]["prefetch"] if prefetch.using == "sparse"]
    expected = keywords.query_vector(asked, KEY)
    assert sparse.query.indices == expected.indices
    assert sparse.query.indices == sorted({keywords.token_number(KEY, token) for token in keywords.tokens(asked)})
    assert all(math.isclose(value, 1.0) for value in sparse.query.values)
    assert len(sparse.query.values) == len(expected.indices)


def test_a_refusal_of_the_backend_fails_the_job_with_its_code_and_no_retry(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    stand_in.passages_status = 403

    run = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("system", [SRD])])

    assert run.outcome == Outcome.failed("scope.passage_refused", retry=False)


def test_an_id_the_backend_does_not_hold_in_the_scope_is_refused(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    del stand_in.passages[BY_KEY["srd-vorpal-sword"].passage_id]

    run = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("system", [SRD])])

    assert run.outcome == Outcome.failed("scope.passage_refused", retry=False)


def test_a_store_down_or_ollama_down_is_retryable_and_reads_no_passage(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-vorpal"].question
    down = IndexSettings(qdrant_url="http://127.0.0.1:9")
    job = claim(stand_in, question_input(asked, [tier("system", [SRD])]))
    store_down = question.QuestionProbe(
        JobsApi(stand_in.url, CREDENTIAL),
        retrieval_fixtures.RecordedOllama().embedder(),
        lambda: store.passage_store(down),
    )(job, threading.Event())

    ollama_down = ask(
        stand_in, indexed, asked, [tier("system", [SRD])], retrieval_fixtures.RecordedOllama(status=503)
    ).outcome

    assert store_down == Outcome.failed("retrieval.store_unavailable")
    assert ollama_down == Outcome.failed("retrieval.embedding_unavailable")
    assert passages_requests(stand_in) == []


def test_a_passages_route_down_is_retryable(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    stand_in.passages_status, stand_in.passages_code = 503, "server.unavailable"

    run = ask(stand_in, indexed, QUESTIONS["q-vorpal"].question, [tier("system", [SRD])])

    assert run.outcome == Outcome.failed("retrieval.passages_unavailable")


@dataclass
class OddReader:
    """A passages route that fails in transit, or answers what the contract does not."""

    answer: str

    def passages(self, job: ClaimedJob, ids: list[str]) -> PassagesAnswer:
        if self.answer == "unreachable":
            raise httpx.ConnectError("refused")
        if self.answer == "missing":
            return PassagesAnswer(
                200, passages=[ReadPassage(passage_id, "system", 1, "t", []) for passage_id in ids[1:]]
            )
        return PassagesAnswer(200, passages=[ReadPassage(passage_id, "campaign", 1, "t", []) for passage_id in ids])


@pytest.mark.parametrize("answer", ["unreachable", "missing", "another tier"])
def test_a_passages_answer_out_of_the_contract_is_retryable(stand_in: StandIn, indexed: Library, answer: str) -> None:
    serve_fixtures(stand_in)
    job = claim(stand_in, question_input(QUESTIONS["q-vorpal"].question, [tier("system", [SRD])]))

    outcome = question.QuestionProbe(
        OddReader(answer), retrieval_fixtures.RecordedOllama().embedder(), lambda: local(indexed.spy)
    )(job, threading.Event())

    assert outcome == Outcome.failed("retrieval.passages_unavailable")


def test_a_question_the_model_refuses_as_too_long_fails_without_a_retry(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)

    class TooLong(retrieval_fixtures.RecordedOllama):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": "the input length exceeds the context length"})

    run = ask(stand_in, indexed, "x" * 4000, [tier("system", [SRD])], TooLong())

    assert run.outcome == Outcome.failed("retrieval.question_too_long", retry=False)


def test_an_unrecorded_question_fails_the_test(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)

    with pytest.raises(AssertionError, match="unrecorded"):
        ask(stand_in, indexed, "A question nobody recorded?", [tier("system", [SRD])])


@pytest.mark.parametrize(
    "change",
    [
        {"question": ""},
        {"question": "x" * 4001},
        {"question": None},
        {"owner": "not-a-uuid"},
        {"tokenKey": base64.b64encode(b"short").decode()},
        {"tokenKey": "not base64!"},
        {"tiers": [tier("system", [SRD]), tier("campaign", [PT])]},
        {"tiers": [tier("system", [SRD]), tier("system", [PT])]},
        {"tiers": [tier("elsewhere", [SRD])]},
        {"tiers": [tier("other", [SRD]), tier("system", [PT])]},
        {"tiers": [tier("other", [SRD]), tier("other", [PT])]},
        {"tiers": [tier("system", ["not-a-uuid"])]},
        {"tiers": [tier("system", [SRD, SRD])]},
        {"tiers": [{"tier": "system", "sources": [SRD]}]},
        {"tiers": None},
        # Story 3.8: modelKnowledge, when present, is a boolean.
        {"modelKnowledge": "true"},
        {"modelKnowledge": 1},
        {"modelKnowledge": None},
        # Contract 1.38.0: ownContent, when present, is a boolean.
        {"ownContent": "true"},
        {"ownContent": 1},
        {"ownContent": None},
        # Contract 1.40.0: so is rolls.
        {"rolls": "true"},
        {"rolls": None},
        # Story 3.10: history, when present, is at most 6 earlier turns of exactly a question and an answer.
        {"history": None},
        {"history": {"question": "x", "answer": "y"}},
        {"history": [{"question": "x", "answer": "y"}] * 7},
        {"history": [{"question": "x"}]},
        {"history": [{"question": "x", "answer": "y", "id": "z"}]},
        {"history": [{"question": "", "answer": "y"}]},
        {"history": [{"question": "x" * 4001, "answer": "y"}]},
        {"history": [{"question": "x", "answer": "y" * 4001}]},
        {"history": [{"question": 1, "answer": "y"}]},
        {"history": [{"question": "x", "answer": None}]},
        {"history": ["x"]},
        # Story 7.1: party, when present, holds a size and a level, each a whole number of 1 or more, at least one,
        # nothing else.
        {"party": None},
        {"party": {}},
        {"party": [4, 5]},
        {"party": {"size": 0}},
        {"party": {"size": 2.5}},
        {"party": {"size": "4"}},
        {"party": {"size": True}},
        {"party": {"level": 0}},
        {"party": {"level": -3}},
        {"party": {"level": 2.5}},
        {"party": {"size": None, "level": 5}},
        {"party": {"size": 4, "players": ["Ana"]}},
    ],
)
def test_an_input_that_is_not_the_backends_fails_without_a_retry(
    stand_in: StandIn, indexed: Library, change: dict[str, Any]
) -> None:
    serve_fixtures(stand_in)
    job = claim(stand_in, {**question_input("Vorpal Sword", [tier("system", [SRD])]), **change})

    outcome = question.QuestionProbe(
        JobsApi(stand_in.url, CREDENTIAL), retrieval_fixtures.RecordedOllama().embedder(), lambda: local(indexed.spy)
    )(job, threading.Event())

    assert outcome == Outcome.failed("retrieval.input_invalid", retry=False)


def test_history_is_read_oldest_first_absent_is_none_and_a_search_input_carries_none() -> None:
    raw = question_input("Vorpal Sword", [tier("system", [SRD])])
    assert search.question_input(raw).history == ()
    assert search.question_input({**raw, "history": []}).history == ()
    earlier = [{"question": "Primeira?", "answer": ""}, {"question": "Segunda?", "answer": "😀" * 4000}]
    checked = search.question_input({**raw, "history": earlier})
    assert [(turn.question, turn.answer) for turn in checked.history] == [
        ("Primeira?", ""),
        ("Segunda?", "😀" * 4000),
    ]
    # Never printed, and the search reads the question alone.
    assert "Primeira" not in repr(checked)
    assert checked.question == "Vorpal Sword"
    query = {**raw, "query": raw.pop("question")}
    assert search.question_input(query, field="query").history == ()
    with pytest.raises(search.InputInvalid):
        search.question_input({**query, "history": []}, field="query")


def test_the_party_is_read_absent_is_none_and_a_search_input_carries_none() -> None:
    raw = question_input("Vorpal Sword", [tier("system", [SRD])])
    assert search.question_input(raw).party is None
    assert search.question_input({**raw, "party": {"size": 4, "level": 5}}).party == search.Party(size=4, level=5)
    assert search.question_input({**raw, "party": {"level": 40}}).party == search.Party(level=40)
    assert search.question_input({**raw, "party": {"size": 20, "level": 999}}).party == search.Party(20, 999)
    # No upper bound here: the backend owns the limits, so a raised one never fails a question.
    assert search.question_input({**raw, "party": {"size": 21, "level": 1000}}).party == search.Party(21, 1000)
    assert search.question_input({**raw, "party": {"size": 1}}).party == search.Party(size=1)
    query = {**raw, "query": raw.pop("question")}
    with pytest.raises(search.InputInvalid):
        search.question_input({**query, "party": {"size": 4}}, field="query")


def test_model_knowledge_is_read_from_the_input_and_absent_is_off() -> None:
    raw = question_input("Vorpal Sword", [tier("system", [SRD])])
    assert search.question_input(raw).model_knowledge is False
    assert search.question_input({**raw, "modelKnowledge": False}).model_knowledge is False
    assert search.question_input({**raw, "modelKnowledge": True}).model_knowledge is True


def test_own_content_is_read_from_the_input_and_absent_is_off() -> None:
    # Internal contract 1.38.0: a backend that takes the own tier word says so; an older one sends nothing.
    raw = question_input("Vorpal Sword", [tier("system", [SRD])])
    assert search.question_input(raw).own_content is False
    assert search.question_input({**raw, "ownContent": False}).own_content is False
    assert search.question_input({**raw, "ownContent": True}).own_content is True
    assert search.question_input(raw).rolls is False
    assert search.question_input({**raw, "rolls": True}).rolls is True


def test_the_handed_over_ids_are_logged_never_the_question_a_text_or_the_key(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-en-tavern"].question

    run = ask(stand_in, indexed, asked, [tier("campaign", [PT]), tier("system", [SRD])])

    captured = capsys.readouterr()
    logged = captured.out + captured.err
    done = [line for line in log_lines(captured.out) if line["event"] == "retrieval.search_done"]
    assert done[0]["ids"] == run.ids
    assert done[0]["tiers"] == 2
    assert {"embedSeconds", "searchSeconds", "readSeconds"} <= set(done[0])
    # No pending passage was read: no pending read, no ranking to time.
    assert not {"pendingSeconds", "rankSeconds"} & set(done[0])
    for secret in (asked, "smugglers", "Osvaldo", "contrabandistas", base64.b64encode(KEY).decode(), KEY.hex()):
        assert secret not in logged
    checked = search.question_input(run.job.input)
    assert asked not in repr(checked)
    assert base64.b64encode(KEY).decode() not in repr(checked)


# --- the parts


def test_the_question_is_embedded_under_the_query_prompt_with_no_truncation() -> None:
    ollama = retrieval_fixtures.RecordedOllama()
    asked = QUESTIONS["q-vorpal"].question

    vector = ollama.embedder().embed_query(asked)

    assert ollama.calls == [[f"task: search result | query: {asked}"]]
    assert abs(sum(value * value for value in vector) - 1.0) < 1e-9


def pending(passage_id: str, text: str, question: str) -> search.PendingPassage:
    return search.PendingPassage(passage_id, search.question_terms(question).intersection(keywords.tokens(text)))


def test_the_pending_ranking_weighs_shared_tokens_by_rarity_and_fusion_sums_an_ids_scores_in_one_entry() -> None:
    asked = "espada vorpal de prata"
    read = [
        pending("a", "uma espada", asked),
        pending("b", "nada aqui", asked),
        pending("c", "espada vorpal", asked),
        pending("d", "a prata", asked),
        pending("e", "a espada de prata", asked),
    ]
    weights = search.rarity(read)
    # N = 5 passages: "espada" in 3, "vorpal" in 1, "prata" in 2, "de" in 1; BM25's ln(1 + (N - df + 0.5) / (df + 0.5)).
    assert weights == pytest.approx(
        {"espada": math.log(1 + 2.5 / 3.5), "vorpal": math.log(4), "prata": math.log(1 + 3.5 / 2.5), "de": math.log(4)}
    )
    # A token in every passage weighs about 0, never below it.
    everywhere = [pending(f"w{index}", "espada", asked) for index in range(1000)]
    assert 0 < search.rarity(everywhere)["espada"] < 0.001
    ranked = search.rank_pending(read, weights)
    # "e" (espada + de + prata) above "c" (espada + vorpal); "b" shares nothing and is dropped.
    assert ranked == ["e", "c", "d", "a"]
    # Ties keep input order.
    twins = [pending("x", "prata", asked), pending("y", "prata", asked)]
    assert search.rank_pending(twins, search.rarity(twins)) == ["x", "y"]
    assert search.rarity([]) == {}
    # A token missing from the weights counts 0; a passage scoring 0 is dropped.
    assert search.rank_pending([pending("z", "vorpal", asked), *twins], {"prata": 1.0}) == ["x", "y"]
    # One-character tokens (the "s" of "Tarrasque's", the "a" here) are never compared.
    assert search.question_terms("What is the Tarrasque's AC? a espada") == frozenset(
        {"what", "is", "the", "tarrasque", "ac", "espada"}
    )

    found = [store.Found("x", 1.0), store.Found("y", 0.6), store.Found("c", 0.4)]
    fused = search.fuse(found, ["c", "a", "d"], limit=4)
    # "c" is one entry whose scores add up (0.4 + 1/2 as the first pending): above "y", where neither list alone puts
    # it; "a" (1/3) follows; "d" (1/4) is cut.
    assert fused == ["x", "c", "y", "a"]
    assert search.fuse([], [], limit=8) == []


@pytest.mark.parametrize(
    "asked",
    [
        "What is the Tarrasque's armor class and challenge rating?",
        "What is the armor class and challenge rating of the Tarrasque?",
        # A wordy phrasing: 100 of the 241 passages share 8 of its words; the rarest token still decides.
        WORDY_TARRASQUE,
        "What is the Tarrasque's challenge rating?",
    ],
)
def test_a_rare_name_outweighs_common_words_the_tarrasque_stat_block_ranks_first(asked: str) -> None:
    # The stack check's shape: SRD 5.2.1 writes "AC" and "CR" in a stat block, so the Tarrasque's shares only its name
    # (and common words) with the question, while rules passages share "armor", "class" and "challenge".
    texts = [f"The armor class of a creature in this class of rules {i}." for i in range(100)]
    texts += [f"The challenge of the encounter {i}." for i in range(30)]
    texts += [f"Armor Class and challenge: the rules {i}." for i in range(10)]
    texts += [f"The spell's area and its range {i}." for i in range(100)]
    texts.insert(150, "Tarrasque. Gargantuan Monstrosity. AC 25. HP 697. The Tarrasque's carapace. CR 30.")
    read = [pending(f"p{index}", text, asked) for index, text in enumerate(texts)]

    ranked = search.rank_pending(read, search.rarity(read))

    assert ranked[0] == "p150"
    # Counting shared tokens, as before, put it below every rules passage sharing armor, class and challenge.
    if {"armor", "class", "challenge"} <= search.question_terms(asked):
        rules = [item for item in read if {"armor", "class", "challenge"} <= item.terms]
        assert rules
        assert all(len(item.terms) > len(read[150].terms) for item in rules)


def test_ranking_compares_plain_tokens_and_never_computes_an_hmac(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: object) -> None:
        raise AssertionError("an HMAC in the pending ranking")

    monkeypatch.setattr(keywords, "token_number", refused)
    monkeypatch.setattr(keywords, "keyword_vector", refused)
    monkeypatch.setattr(keywords, "query_vector", refused)
    monkeypatch.setattr(search, "query_vector", refused)
    ids = [str(uuid.uuid4()) for _ in range(300)]
    texts = {
        item: f"texto {index} sobre a espada vorpal" if index % 7 == 0 else f"texto {index}"
        for index, item in enumerate(ids)
    }

    class TextReader(PageReader):
        def passages(self, job: ClaimedJob, page_ids: list[str]) -> PassagesAnswer:
            answer = super().passages(job, page_ids)
            assert answer.passages is not None
            return PassagesAnswer(
                200,
                passages=[
                    ReadPassage(item.passage_id, item.tier, 1, texts[item.passage_id], []) for item in answer.passages
                ],
            )

    terms = search.question_terms("a espada vorpal")
    read = search.read_pending(TextReader(), fake_job(), [("system", ids)], terms=terms, clock=lambda: 0.0)
    passages = read["system"].passages

    # Each passage keeps only the question's tokens it contains, not its text.
    assert passages[0].terms == frozenset({"espada", "vorpal"})
    assert passages[1].terms == frozenset()
    assert "texto" not in repr(passages[0])
    ranked = search.rank_pending(passages, search.rarity(passages))
    assert ranked == [ids[index] for index in range(0, 300, 7)]


def test_a_search_without_a_source_asks_nothing_and_one_without_keywords_has_no_sparse_prefetch(
    indexed: Library,
) -> None:
    passages = store.PassageStore(indexed.spy)  # type: ignore[arg-type]
    dense = retrieval_fixtures.RecordedOllama().embedder().embed_query(QUESTIONS["q-vorpal"].question)
    before = len(indexed.spy.queries)

    assert passages.search(OWNER, [], dense, keywords.Sparse([], []), 8) == []
    assert len(indexed.spy.queries) == before

    found = passages.search(OWNER, [SRD], dense, keywords.Sparse([], []), 8)

    assert BY_KEY["srd-vorpal-sword"].passage_id in [item.passage_id for item in found]
    assert [prefetch.using for prefetch in indexed.spy.queries[-1]["prefetch"]] == ["dense"]
    assert indexed.spy.queries[-1]["query_filter"].must[0].match == models.MatchValue(value=OWNER)


@pytest.mark.parametrize(
    "text",
    [
        "The Tarrasque's Armor Class is 25; its challenge rating is 30.",
        "armor_class armorclass ARMOR-class class2 2class the_tarrasque tarrasques",
        "Classes and sub-classes: the class of a creature.",
        "",
        "   ",
        "A espada vorpal da Ordem de Cristo, fundada em 1319.",
        "Ação de classe: a Tarrasque é uma criatura colossal.",
        "\uff34\uff41\uff52\uff52\uff41\uff53\uff51\uff55\uff45 (fullwidth) and \ufb01re (ligature) and Stra\u00dfe",
    ],
)
def test_the_terms_found_in_a_text_are_exactly_its_folded_tokens_that_are_terms(text: str) -> None:
    # The ASCII fast path (one regex over the lowered text) and the folded tokens agree, word boundaries included.
    terms = search.question_terms(
        "What is the Tarrasque's armor class and challenge rating? espada acao classe criatura fire strasse"
    )
    assert search.terms_in(text, terms) == terms.intersection(keywords.tokens(text))


def test_a_question_with_no_ascii_term_finds_none_in_ascii_text() -> None:
    terms = frozenset({"ação", "straße"})
    assert search.terms_in("Plain ASCII text about acao and strasse.", terms) == frozenset()


# --- the library search (Story 3.9)

SEARCHES = {item.key: item for item in retrieval_fixtures.searches()}


def search_input(text: str, tiers: list[dict[str, Any]]) -> dict[str, Any]:
    return {"query": text, "owner": OWNER, "tiers": tiers, "tokenKey": base64.b64encode(KEY).decode()}


def library_search(
    stand_in: StandIn, lib: Library, text: str, tiers: list[dict[str, Any]], job_input: dict[str, Any] | None = None
) -> Run:
    """The `library.search` handler over the claim of a job with this search input."""
    job_id = stand_in.offer(lane_search.KIND, job_input or search_input(text, tiers), new_trace_id())
    answer = JobsApi(stand_in.url, CREDENTIAL).claim(UUID(job_id), new_trace_id())
    assert answer.job is not None
    handler = lane_search.SearchJob(
        JobsApi(stand_in.url, CREDENTIAL), retrieval_fixtures.RecordedOllama().embedder(), lambda: local(lib.spy)
    )
    return Run(handler(answer.job, threading.Event()), answer.job)


def test_an_exact_phrase_from_a_fixture_passage_ranks_that_passage_first(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    phrase = SEARCHES["s-to-fire-damage"]
    frost = BY_KEY["srd-frost-brand"].passage_id
    # The phrase is in Frost Brand's text alone, and by meaning alone two passages about fire come before it.
    assert [item.key for item in PASSAGES if phrase.query.lower() in item.text.lower()] == ["srd-frost-brand"]
    by_meaning = ask(stand_in, indexed, phrase.query, [tier("system", [SRD])]).ids
    assert by_meaning.index(frost) > 0

    ids = library_search(stand_in, indexed, phrase.query, [tier("system", [SRD])]).ids

    assert ids[0] == frost
    # The rest keep the order of their meaning.
    assert [item for item in ids if item != frost][:2] == [item for item in by_meaning if item != frost][:2]


def test_every_passage_holding_the_query_comes_first_in_its_ranked_order(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    searched = SEARCHES["s-fire-damage"]
    holding = {BY_KEY[key].passage_id for key in searched.expected}
    assert {item.passage_id for item in PASSAGES if "fire damage" in item.text.lower()} == holding

    ids = library_search(stand_in, indexed, searched.query, [tier("system", [SRD])]).ids

    assert set(ids[:3]) == holding
    assert holding.isdisjoint(ids[3:])
    by_meaning = ask(stand_in, indexed, searched.query, [tier("system", [SRD])]).ids
    assert ids[:3] == [item for item in by_meaning if item in holding]


def test_the_exact_query_moves_up_whatever_its_case_or_accents_from_a_pending_passage(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    asked = QUESTIONS["q-pending"].question  # "Quem é Osvaldo Brandão?"
    pending = [str(uuid.uuid4()) for _ in range(3)]
    stand_in.passages[pending[0]] = StandInPassage(NEW, "Osvaldo Brandão, Osvaldo e Brandão: quem é quem.", ["N"], 1)
    stand_in.passages[pending[1]] = StandInPassage(NEW, "No cais:   QUEM E\nOSVALDO BRANDAO? Ninguém sabe.", ["N"], 2)
    stand_in.passages[pending[2]] = StandInPassage(NEW, "Página sem nada a ver.", ["N"], 3)

    ids = library_search(stand_in, indexed, asked, [tier("campaign", [PT, NEW], pending)]).ids

    assert ids[0] == pending[1]
    assert pending[0] in ids
    assert pending[2] not in ids


def test_only_the_scopes_passages_are_returned_and_every_query_is_filtered_on_the_owner_and_the_tiers_sources(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    run = library_search(
        stand_in,
        indexed,
        SEARCHES["s-fire-damage"].query,
        [tier("campaign", [PT]), tier("system", []), tier("other", [SRD])],
    )

    # 10 campaign and 15 other candidates, merged: the result is cut to the backend's 20, each once.
    assert len(run.ids) == lane_search.LIMIT == 20
    assert len(set(run.ids)) == 20
    assert indexed.outside_ids.isdisjoint(run.ids)
    assert all(item in stand_in.passages for item in run.ids)
    queries = indexed.spy.queries[before:]
    assert len(queries) == 2
    for query, sources in zip(queries, ([PT], [SRD]), strict=True):
        # Story 4.3 part B: the library search answers records too, so it has no condition on record_type.
        expected = models.Filter(
            must=[
                models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
                models.FieldCondition(key="source", match=models.MatchAny(any=sources)),
            ]
        )
        assert query["query_filter"] == expected
        assert all(prefetch.filter == expected for prefetch in query["prefetch"])
        assert query["limit"] == lane_search.LIMIT


def test_up_to_20_candidates_a_tier_are_read_and_20_ids_returned(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)

    run = library_search(stand_in, indexed, SEARCHES["s-fire-damage"].query, [tier("system", [SRD, PT])])

    assert len(run.ids) == 20
    assert len(set(run.ids)) == 20
    fetched = passages_requests(stand_in)
    assert len(fetched) == 1
    assert len(fetched[0]) == 20
    assert set(run.ids) == set(fetched[0])


def test_an_empty_scope_asks_nothing_and_finds_nothing(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    before = len(indexed.spy.queries)

    run = library_search(
        stand_in, indexed, "Vorpal Sword", [tier("campaign", []), tier("system", []), tier("other", [])]
    )

    assert run.ids == []
    assert len(indexed.spy.queries) == before
    assert passages_requests(stand_in) == []


@pytest.mark.parametrize(
    "job_input",
    [
        {"question": "Vorpal Sword", "owner": OWNER, "tiers": [], "tokenKey": base64.b64encode(KEY).decode()},
        {"query": "", "owner": OWNER, "tiers": [], "tokenKey": base64.b64encode(KEY).decode()},
        {"query": "a" * 501, "owner": OWNER, "tiers": [], "tokenKey": base64.b64encode(KEY).decode()},
        {"query": 5, "owner": OWNER, "tiers": [], "tokenKey": base64.b64encode(KEY).decode()},
        {"query": "Vorpal Sword", "owner": "nope", "tiers": [], "tokenKey": base64.b64encode(KEY).decode()},
    ],
)
def test_a_search_input_that_is_not_the_backends_fails_without_a_retry(
    stand_in: StandIn, indexed: Library, job_input: dict[str, Any]
) -> None:
    serve_fixtures(stand_in)

    run = library_search(stand_in, indexed, "", [], job_input)

    assert run.outcome == Outcome.failed("retrieval.input_invalid", retry=False)


def test_a_query_of_500_code_points_is_accepted_and_a_question_input_keeps_its_own_limit() -> None:
    raw = search_input("\U0001f409" * 500, [tier("system", [SRD])])
    assert search.question_input(raw, field="query").question == "\U0001f409" * 500
    with pytest.raises(search.InputInvalid):
        search.question_input(raw)
    with pytest.raises(ValueError, match="other"):
        search.question_input(raw, field="other")


def test_a_refusal_of_the_backend_fails_the_search_with_its_code_and_no_retry(
    stand_in: StandIn, indexed: Library
) -> None:
    serve_fixtures(stand_in)
    stand_in.passages_status = 403

    run = library_search(stand_in, indexed, "Vorpal Sword", [tier("system", [SRD])])

    assert run.outcome == Outcome.failed("scope.passage_refused", retry=False)


def test_a_store_down_or_ollama_down_is_retryable(stand_in: StandIn, indexed: Library) -> None:
    serve_fixtures(stand_in)
    down = IndexSettings(qdrant_url="http://127.0.0.1:9")
    job_id = stand_in.offer(lane_search.KIND, search_input("Vorpal Sword", [tier("system", [SRD])]), new_trace_id())
    job = JobsApi(stand_in.url, CREDENTIAL).claim(UUID(job_id), new_trace_id()).job
    assert job is not None

    store_down = lane_search.SearchJob(
        JobsApi(stand_in.url, CREDENTIAL),
        retrieval_fixtures.RecordedOllama().embedder(),
        lambda: store.passage_store(down),
    )(job, threading.Event())
    ollama_down = lane_search.SearchJob(
        JobsApi(stand_in.url, CREDENTIAL),
        retrieval_fixtures.RecordedOllama(status=503).embedder(),
        lambda: local(indexed.spy),
    )(job, threading.Event())

    assert store_down == Outcome.failed("retrieval.store_unavailable")
    assert ollama_down == Outcome.failed("retrieval.embedding_unavailable")
    assert passages_requests(stand_in) == []


def test_the_ids_are_logged_never_the_query_a_text_or_the_key(
    stand_in: StandIn, indexed: Library, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)
    query = SEARCHES["s-to-fire-damage"].query

    run = library_search(stand_in, indexed, query, [tier("system", [SRD])])

    captured = capsys.readouterr()
    done = [line for line in log_lines(captured.out) if line["event"] == "retrieval.library_search_done"]
    assert done[0]["ids"] == run.ids
    assert done[0]["exact"] == 1
    candidates = done[0]["candidates"]
    assert isinstance(candidates, int)
    assert candidates >= len(run.ids)
    assert {"embedSeconds", "searchSeconds", "readSeconds", "rerankSeconds"} <= set(done[0])
    for secret in (query, "Frost", "Resistance", base64.b64encode(KEY).decode(), KEY.hex()):
        assert secret not in captured.out + captured.err


def test_the_tiers_are_merged_by_score_with_the_campaign_first_on_a_tie() -> None:
    rankings = [
        search.TierRanking("campaign", [("c1", 0.5), ("c2", 0.2)]),
        search.TierRanking("system", [("s1", 0.5), ("s2", 0.4)]),
        search.TierRanking("other", [("o1", 0.9)]),
    ]

    assert lane_search.merge(rankings) == [
        ("o1", "other"),
        ("c1", "campaign"),
        ("s1", "system"),
        ("s2", "system"),
        ("c2", "campaign"),
    ]
    assert lane_search.merge([]) == []


def read(passage_id: str, text: str) -> ReadPassage:
    return ReadPassage(passage_id=passage_id, tier="campaign", page=1, text=text, section_path=[])


def test_the_passages_holding_the_query_move_to_the_front_in_their_order_whatever_case_accents_or_spacing() -> None:
    found = [
        read("a", "Nothing here."),
        read("b", "A Coroa de\n  ESPINHOS e outras."),
        read("c", "coroa de espinhos"),
        read("d", "Coroa, de espinhos"),
    ]

    assert lane_search.exact_first(found, "Côroa de Espinhos") == ["b", "c", "a", "d"]
    assert lane_search.exact_first(found, "   ") == ["a", "b", "c", "d"]
    assert lane_search.exact_first([], "x") == []


class CountingReader:
    """Answers every passages call from a table, recording the ids of each call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def passages(self, job: ClaimedJob, ids: list[str]) -> PassagesAnswer:
        self.calls.append(list(ids))
        return PassagesAnswer(status=200, passages=[read(item, item) for item in ids])


def test_the_candidates_text_is_read_in_calls_of_at_most_100_ids_in_order() -> None:
    reader = CountingReader()
    candidates = [(f"id-{index}", "campaign") for index in range(150)]

    found = lane_search.read_texts(reader, fake_job(), candidates)

    assert [len(call) for call in reader.calls] == [100, 50]
    assert [item.passage_id for item in found] == [item for item, _ in candidates]


# --- records in the library search (Story 4.3 part B)


@dataclass
class RecordLibrary:
    """Every fixture passage indexed as in `library()`, plus record points of the SRD source: an item record with the
    vectors of each of Frost Brand, Flame Tongue and Vorpal Sword, and a spell record with Fireball's. A record point's
    payload names its core type and nothing else of it."""

    spy: Spy
    items: dict[str, str]
    spells: dict[str, str]

    @property
    def records(self) -> set[str]:
        return set(self.items.values()) | set(self.spells.values())


@pytest.fixture(scope="module")
def with_records() -> RecordLibrary:
    lib = library()
    passages = store.PassageStore(lib.spy.client)
    wanted = {
        "srd-frost-brand": "item",
        "srd-flame-tongue": "item",
        "srd-vorpal-sword": "item",
        "srd-fireball": "spell",
    }
    fixtures = [BY_KEY[key] for key in wanted]
    vectors = retrieval_fixtures.RecordedOllama().embedder().embed([(item.title, item.text) for item in fixtures])
    items: dict[str, str] = {}
    spells: dict[str, str] = {}
    points: list[store.Point] = []
    for item, vector in zip(fixtures, vectors, strict=True):
        record_id = str(uuid.uuid4())
        record_type = wanted[item.key]
        (items if record_type == "item" else spells)[item.key] = record_id
        sparse = keywords.keyword_vector(item.text, KEY)
        points.append(
            store.Point(record_id, vector.vector, sparse, OWNER, SRD, "rulebook", item.page, None, record_type)
        )
    passages.upsert(points)
    return RecordLibrary(lib.spy, items, spells)


def records_search(
    stand_in: StandIn, lib: RecordLibrary, text: str, tiers: list[dict[str, Any]], record_type: str | None = None
) -> Run:
    job_input = search_input(text, tiers)
    if record_type is not None:
        job_input["recordType"] = record_type
    return library_search(stand_in, Library(lib.spy), text, tiers, job_input)


def test_a_library_search_returns_records_mixed_with_passages_and_reads_no_records_text(
    stand_in: StandIn, with_records: RecordLibrary
) -> None:
    serve_fixtures(stand_in)
    searched = SEARCHES["s-fire-damage"]
    holding = {BY_KEY[key].passage_id for key in searched.expected}
    before = len(with_records.spy.queries)

    ids = records_search(stand_in, with_records, searched.query, [tier("system", [SRD])]).ids

    # Records come back by their fused rank, next to the passages: those about fire are among the results.
    found = with_records.records.intersection(ids)
    assert {with_records.items["srd-frost-brand"], with_records.spells["srd-fireball"]} <= found
    # The passages holding the query still come first, in their ranked order; the records follow by rank.
    assert set(ids[:3]) == holding
    # Only passages' text is read: a record has no text to read, and its id never goes to the passages route.
    fetched = [item for call in passages_requests(stand_in) for item in call]
    assert with_records.records.isdisjoint(fetched)
    assert set(ids) - found <= set(fetched)
    # The query reads back each point's record type only, with no condition on it.
    query = with_records.spy.queries[before]
    assert query["with_payload"] == models.PayloadSelectorInclude(include=["record_type"])
    assert query["query_filter"] == models.Filter(
        must=[
            models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
            models.FieldCondition(key="source", match=models.MatchAny(any=[SRD])),
        ]
    )


def test_a_record_type_filter_leaves_only_records_of_that_type_and_reads_no_pending_passage(
    stand_in: StandIn, with_records: RecordLibrary
) -> None:
    serve_fixtures(stand_in)
    pending = [str(uuid.uuid4())]
    stand_in.passages[pending[0]] = StandInPassage(NEW, "Fire damage everywhere.", ["N"], 1)
    before = len(with_records.spy.queries)

    spells = records_search(
        stand_in, with_records, SEARCHES["s-fire-damage"].query, [tier("system", [SRD, NEW], pending)], "spell"
    )
    items = records_search(stand_in, with_records, SEARCHES["s-fire-damage"].query, [tier("system", [SRD])], "item")

    assert spells.ids == [with_records.spells["srd-fireball"]]
    assert set(items.ids) == set(with_records.items.values())
    # No passage at all: neither a pending one (none is read) nor an indexed one.
    assert passages_requests(stand_in) == []
    query = with_records.spy.queries[before]
    expected = models.Filter(
        must=[
            models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
            models.FieldCondition(key="source", match=models.MatchAny(any=[SRD, NEW])),
            models.FieldCondition(key="record_type", match=models.MatchValue(value="spell")),
        ]
    )
    assert query["query_filter"] == expected
    assert all(prefetch.filter == expected for prefetch in query["prefetch"])


# --- Story 4.4 part B: the scope's record type keys


@dataclass
class TalentLibrary:
    """Every fixture passage indexed as in `library()`, plus two record points of the SRD source: a `talento` record
    (a type the GM approved) with Flame Tongue's vectors and a `spell` record with Fireball's."""

    spy: Spy
    talent: str
    spell: str


@pytest.fixture(scope="module")
def with_talent() -> TalentLibrary:
    lib = library()
    found: dict[str, str] = {}
    points: list[store.Point] = []
    wanted = {"srd-flame-tongue": "talento", "srd-fireball": "spell"}
    fixtures = [BY_KEY[key] for key in wanted]
    vectors = retrieval_fixtures.RecordedOllama().embedder().embed([(item.title, item.text) for item in fixtures])
    for item, vector in zip(fixtures, vectors, strict=True):
        record_id = str(uuid.uuid4())
        found[wanted[item.key]] = record_id
        sparse = keywords.keyword_vector(item.text, KEY)
        points.append(
            store.Point(record_id, vector.vector, sparse, OWNER, SRD, "rulebook", item.page, None, wanted[item.key])
        )
    store.PassageStore(lib.spy.client).upsert(points)
    return TalentLibrary(lib.spy, found["talento"], found["spell"])


CORE_KEYS = ["character_sheet", "creature", "dungeon", "encounter", "item", "note", "rule", "spell"]


def with_keys(job_input: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {**job_input, "recordTypes": keys}


def test_a_library_search_finds_only_records_of_the_scopes_keys(stand_in: StandIn, with_talent: TalentLibrary) -> None:
    serve_fixtures(stand_in)
    text = SEARCHES["s-fire-damage"].query
    tiers = [tier("system", [SRD])]
    lib = Library(with_talent.spy)

    # Matrix row "Two systems": the campaign's system never approved `talento`, so its record is never found.
    before = len(with_talent.spy.queries)
    without = library_search(stand_in, lib, text, tiers, with_keys(search_input(text, tiers), CORE_KEYS)).ids
    assert with_talent.talent not in without
    assert with_talent.spell in without
    query = with_talent.spy.queries[before]
    allowed = models.FieldCondition(key="record_type", match=models.MatchAny(any=CORE_KEYS))
    no_type = models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type"))
    assert query["query_filter"].must[-1] == models.Filter(should=[no_type, allowed])
    # Its system approved it: the record comes back, and the search's filter by its key finds only it.
    keys = sorted([*CORE_KEYS, "talento"])
    found = library_search(stand_in, lib, text, tiers, with_keys(search_input(text, tiers), keys)).ids
    assert with_talent.talent in found
    filtered = with_keys({**search_input(text, tiers), "recordType": "talento"}, keys)
    assert library_search(stand_in, lib, text, tiers, filtered).ids == [with_talent.talent]
    # A filter by a key the scope does not have finds nothing, and asks for no passage.
    outside = with_keys({**search_input(text, tiers), "recordType": "talento"}, CORE_KEYS)
    assert library_search(stand_in, lib, text, tiers, outside).ids == []
    # Without `recordTypes` (a backend before internal contract 1.21.0) nothing is limited.
    assert with_talent.talent in library_search(stand_in, lib, text, tiers).ids


def test_an_answers_records_search_keeps_to_the_scopes_keys(stand_in: StandIn, with_talent: TalentLibrary) -> None:
    serve_fixtures(stand_in)
    stand_in.records[with_talent.talent] = StandInRecord(SRD, "talento", "Língua Flamejante", [], 1, ["Talentos"])
    stand_in.records[with_talent.spell] = StandInRecord(SRD, "spell", "Fireball", [], 1, ["Magias"])
    text = SEARCHES["s-fire-damage"].query
    tiers = [tier("system", [SRD])]
    api = JobsApi(stand_in.url, CREDENTIAL)

    def sources(keys: list[str]) -> search.Sources:
        job = claim(stand_in, with_keys(question_input(text, tiers), keys))
        return search.find_sources(
            job,
            search.question_input(job.input),
            embedder=retrieval_fixtures.RecordedOllama().embedder(),
            stores=lambda: local(with_talent.spy),
            reader=api,
            log=TraceLog("test", job.trace_id),
            record_reader=api,
        )

    before = len(with_talent.spy.queries)
    core = [item.record_id for item in sources(CORE_KEYS).records]
    assert with_talent.talent not in core
    assert with_talent.spell in core
    records_query = with_talent.spy.queries[before + 1]
    assert records_query["query_filter"] == models.Filter(
        must=[
            models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
            models.FieldCondition(key="source", match=models.MatchAny(any=[SRD])),
            models.FieldCondition(key="record_type", match=models.MatchAny(any=CORE_KEYS)),
        ]
    )
    # The passages search is untouched: passages only, as before.
    assert_filtered(with_talent.spy.queries[before], [SRD])
    approved = sources(sorted([*CORE_KEYS, "talento"])).records
    assert with_talent.talent in [item.record_id for item in approved]
    assert next(item.type for item in approved if item.record_id == with_talent.talent) == "talento"


@pytest.mark.parametrize(
    "keys",
    ["spell", [""], ["Spell"], ["spell", "spell"], ["3d6"], [5], ["a" * 33], ["x"] * (search.MAX_RECORD_TYPES + 1)],
)
def test_record_type_keys_that_are_not_a_list_of_distinct_keys_are_invalid(keys: object) -> None:
    for raw, field_name in (
        (search_input("Vorpal Sword", [tier("system", [SRD])]), "query"),
        (question_input("Vorpal Sword", [tier("system", [SRD])]), "question"),
    ):
        raw["recordTypes"] = keys
        with pytest.raises(search.InputInvalid):
            search.question_input(raw, field=field_name)
        raw["recordTypes"] = ["spell", "talento"]
        assert search.question_input(raw, field=field_name).record_types == ("spell", "talento")
        raw["recordTypes"] = []
        assert search.question_input(raw, field=field_name).record_types == ()
        del raw["recordTypes"]
        assert search.question_input(raw, field=field_name).record_types is None


def test_no_key_at_all_leaves_passages_only_or_nothing() -> None:
    no_type = models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type"))
    everything = store._sources_filter(OWNER, [SRD], store.limited(store.EVERYTHING, ()))
    assert isinstance(everything.must, list)
    assert everything.must[-1] == no_type
    nothing = store._sources_filter(OWNER, [SRD], store.limited(store.RECORDS, ()))
    assert isinstance(nothing.must, list)
    assert nothing.must_not == [no_type]
    assert no_type in nothing.must
    assert store.limited(store.RECORDS, None) == store.RECORDS
    # A type filter never falls back to passages: with no allowed key, or one that lacks its key, it matches nothing.
    for keys in ((), ("spell",)):
        typed = store._sources_filter(OWNER, [SRD], store.limited(store.records_of("talento"), keys))
        assert isinstance(typed.must, list)
        assert typed.must_not == [no_type]
        assert no_type in typed.must
    allowed = store._sources_filter(OWNER, [SRD], store.limited(store.records_of("talento"), ("talento",)))
    assert allowed.must_not is None
    assert isinstance(allowed.must, list)
    assert allowed.must[-1] == models.FieldCondition(key="record_type", match=models.MatchValue(value="talento"))


def serve_records(stand_in: StandIn, lib: RecordLibrary) -> None:
    """The backend holds each record point of `lib` as a record of the SRD source, named after its fixture passage."""
    for key, record_id in {**lib.items, **lib.spells}.items():
        item = BY_KEY[key]
        record_type = "item" if key in lib.items else "spell"
        stand_in.records[record_id] = StandInRecord(
            SRD, record_type, item.title, [("Fonte", "SRD")], item.page, list(item.section_path)
        )


def find_sources(stand_in: StandIn, lib: Library, text: str, tiers: list[dict[str, Any]]) -> search.Sources:
    """`find_sources` with a record reader, as an answer calls it (Story 4.3 part C)."""
    job = claim(stand_in, question_input(text, tiers))
    api = JobsApi(stand_in.url, CREDENTIAL)
    return search.find_sources(
        job,
        search.question_input(job.input),
        embedder=retrieval_fixtures.RecordedOllama().embedder(),
        stores=lambda: local(lib.spy),
        reader=api,
        log=TraceLog("test", job.trace_id),
        record_reader=api,
    )


def records_requests(stand_in: StandIn) -> list[list[str]]:
    return [json.loads(item["body"])["ids"] for item in stand_in.requests if item["path"].endswith("/records")]


def test_an_answer_gets_records_only_through_the_records_search(
    stand_in: StandIn, with_records: RecordLibrary, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)
    serve_records(stand_in, with_records)
    text = SEARCHES["s-fire-damage"].query
    tiers = [tier("campaign", [PT]), tier("system", [SRD])]
    passages_only = find(stand_in, Library(with_records.spy), text, tiers)
    before = len(with_records.spy.queries)

    found = find_sources(stand_in, Library(with_records.spy), text, tiers)

    # The passages are exactly what the passages search alone hands over: no record takes a passage's slot.
    assert [item.passage_id for item in found.passages] == [item.passage_id for item in passages_only]
    assert with_records.records.isdisjoint(item.passage_id for item in found.passages)
    # The records come from their own search, at most 4 a tier, each read through the records route only.
    records = [item.record_id for item in found.records]
    assert with_records.spells["srd-fireball"] in records
    assert set(records) <= with_records.records
    assert 0 < len(records) <= search.RECORD_LIMIT
    assert {item.tier for item in found.records} == {"system"}
    fireball = next(item for item in found.records if item.record_id == with_records.spells["srd-fireball"])
    assert (fireball.type, fireball.name, fireball.page) == (
        "spell",
        BY_KEY["srd-fireball"].title,
        BY_KEY["srd-fireball"].page,
    )
    assert [(one.name, one.value) for one in fireball.fields] == [("Fonte", "SRD")]
    assert BY_KEY["srd-fireball"].title not in repr(found)
    assert records_requests(stand_in) == [records]
    assert all(with_records.records.isdisjoint(call) for call in passages_requests(stand_in))
    # Per tier, the passages query as before, then a records-only query of 4 points (any type, never a passage).
    queries = with_records.spy.queries[before:]
    assert len(queries) == 4
    assert_filtered(queries[0], [PT])
    assert_filtered(queries[2], [SRD])
    for query, sources in ((queries[1], [PT]), (queries[3], [SRD])):
        expected = models.Filter(
            must=[
                models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
                models.FieldCondition(key="source", match=models.MatchAny(any=sources)),
            ],
            must_not=[models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type"))],
        )
        assert query["query_filter"] == expected
        assert all(prefetch.filter == expected for prefetch in query["prefetch"])
        assert query["limit"] == search.RECORD_LIMIT
        assert query["with_payload"] == models.PayloadSelectorInclude(include=["record_type"])
    # The done line keeps the passages' ids and adds the records' ids, nothing of a record's name or field.
    done = [line for line in log_lines(capsys.readouterr().out) if line["event"] == "retrieval.search_done"]
    assert done[-1]["ids"] == [item.passage_id for item in found.passages]
    assert done[-1]["records"] == records
    assert done[0]["records"] == []


def test_a_search_without_a_record_reader_never_queries_records(stand_in: StandIn, with_records: RecordLibrary) -> None:
    serve_fixtures(stand_in)
    before = len(with_records.spy.queries)

    ids = ask(stand_in, Library(with_records.spy), SEARCHES["s-fire-damage"].query, [tier("system", [SRD])]).ids

    assert ids
    assert with_records.records.isdisjoint(ids)
    queries = with_records.spy.queries[before:]
    assert len(queries) == 1
    assert queries[0]["with_payload"] is False
    assert models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type")) in queries[0]["query_filter"].must
    assert records_requests(stand_in) == []


def test_a_refused_records_read_fails_the_answer_with_its_code_and_one_down_is_retryable(
    stand_in: StandIn, with_records: RecordLibrary
) -> None:
    serve_fixtures(stand_in)
    serve_records(stand_in, with_records)
    text = SEARCHES["s-fire-damage"].query

    stand_in.records_status = 403
    with pytest.raises(search.SearchFailed) as refused:
        find_sources(stand_in, Library(with_records.spy), text, [tier("system", [SRD])])
    stand_in.records_status, stand_in.records_code = 503, "server.unavailable"
    with pytest.raises(search.SearchFailed) as down:
        find_sources(stand_in, Library(with_records.spy), text, [tier("system", [SRD])])

    assert (refused.value.code, refused.value.retry) == ("scope.passage_refused", False)
    assert (down.value.code, down.value.retry) == (search.RECORDS_UNAVAILABLE, True)


@pytest.mark.parametrize(
    "answer",
    [
        RecordsAnswer(200, []),
        RecordsAnswer(200, [ReadRecord("r1", "campaign", "spell", 1, "Luz", [RecordField("Nível", "0")], [])]),
        RecordsAnswer(403),
    ],
)
def test_a_records_answer_out_of_order_of_another_tier_or_refused_without_a_code_fails(answer: RecordsAnswer) -> None:
    class Reader:
        def records(self, job: ClaimedJob, ids: list[str]) -> RecordsAnswer:
            return answer

    with pytest.raises(search.SearchFailed) as failed:
        search.read_records(Reader(), fake_job(), ["r1"], {"r1": "system"})

    expected = (search.RECORDS_REFUSED, False) if answer.status == 403 else (search.RECORDS_UNAVAILABLE, True)
    assert (failed.value.code, failed.value.retry) == expected


def test_the_records_are_counted_in_the_done_line_by_ids_only(
    stand_in: StandIn, with_records: RecordLibrary, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)

    run = records_search(stand_in, with_records, SEARCHES["s-fire-damage"].query, [tier("system", [SRD])], "item")

    done = [line for line in log_lines(capsys.readouterr().out) if line["event"] == "retrieval.library_search_done"]
    assert done[0]["ids"] == run.ids
    assert done[0]["records"] == len(run.ids) == 3
    assert done[0]["exact"] == 0


@pytest.mark.parametrize("record_type", ["3d6", "", 5, "Spell", "a" * 33, ["spell"], {"spell": True}])
def test_a_record_type_that_is_not_a_key_or_one_in_a_question_input_is_invalid(record_type: object) -> None:
    raw = search_input("Vorpal Sword", [tier("system", [SRD])])
    raw["recordType"] = record_type
    with pytest.raises(search.InputInvalid):
        search.question_input(raw, field="query")
    for in_question in ("spell", None):
        asked = question_input("Vorpal Sword", [tier("system", [SRD])])
        asked["recordType"] = in_question
        with pytest.raises(search.InputInvalid):
            search.question_input(asked)
    raw["recordType"] = "character_sheet"
    assert search.question_input(raw, field="query").record_type == "character_sheet"
    # Story 4.4 part B: any record type key, an approved type's too.
    raw["recordType"] = "talento"
    assert search.question_input(raw, field="query").record_type == "talento"
    assert search.question_input(search_input("Vorpal Sword", []), field="query").record_type is None


def test_exact_first_moves_the_passages_holding_the_query_and_leaves_records_at_their_rank() -> None:
    found = [read("a", "Nothing here."), read("c", "the Vorpal Sword cuts"), read("e", "vorpal   SWORD")]

    # "r1" and "r2" are records: no text was read for them, so they keep their place among the rest.
    ordered = lane_search.exact_first(found, "Vorpal Sword", ["r1", "a", "c", "r2", "e"])

    assert ordered == ["c", "e", "r1", "a", "r2"]
    assert lane_search.exact_first([], "Vorpal Sword", ["r1", "r2"]) == ["r1", "r2"]
    assert lane_search.exact_first(found, "  ", ["r1", "a"]) == ["r1", "a"]


# --- Story 4.6: questions understand the system's terms

PAIRS = retrieval_fixtures.term_pairs()
SRD_RECORD_TYPES = {
    "srd-vorpal-sword": "item",
    "srd-sword-of-sharpness": "item",
    "srd-sword-of-wounding": "item",
    "srd-sword-of-life-stealing": "item",
    "srd-sun-blade": "item",
    "srd-frost-brand": "item",
    "srd-flame-tongue": "item",
    "srd-dancing-sword": "item",
    "srd-bag-of-holding": "item",
    "srd-fireball": "spell",
}


@dataclass
class SrdRecords:
    """Every fixture passage indexed as in `library()`, plus one record point per SRD passage (15, many more than an
    answer's records search finds): its passage's recorded vectors, a keyword vector of its name and text as the index
    writes a record's, and its type (items and Fireball's spell, the rest rules)."""

    spy: Spy
    ids: dict[str, str]


@pytest.fixture(scope="module")
def srd_records() -> SrdRecords:
    lib = library()
    fixtures = [item for item in PASSAGES if item.srd]
    vectors = retrieval_fixtures.RecordedOllama().embedder().embed([(item.title, item.text) for item in fixtures])
    ids: dict[str, str] = {}
    points: list[store.Point] = []
    for item, vector in zip(fixtures, vectors, strict=True):
        record_id = str(uuid.uuid4())
        ids[item.key] = record_id
        record_type = SRD_RECORD_TYPES.get(item.key, "rule")
        sparse = keywords.keyword_vector(f"{item.title}\n{item.text}", KEY)
        points.append(
            store.Point(record_id, vector.vector, sparse, OWNER, SRD, "rulebook", item.page, None, record_type)
        )
    store.PassageStore(lib.spy.client).upsert(points)
    return SrdRecords(lib.spy, ids)


def serve_srd_records(stand_in: StandIn, lib: SrdRecords) -> None:
    serve_fixtures(stand_in)
    for key, record_id in lib.ids.items():
        item = BY_KEY[key]
        record_type = SRD_RECORD_TYPES.get(key, "rule")
        stand_in.records[record_id] = StandInRecord(
            SRD, record_type, item.title, [], item.page, list(item.section_path)
        )


# How long the stand-in holds back a terms answer that must come late: several seconds, so that "the search did not
# wait for it" is not a race against the rest of the search on a slow machine.
LATE_TERMS_SECONDS = 10.0


def resolved_sources(
    stand_in: StandIn, spy: Spy, text: str, tiers: list[dict[str, Any]], *, resolver: bool = True, budget: float = 5.0
) -> search.Sources:
    """`find_sources` as an answer calls it from Story 4.6: with a record reader and (unless `resolver` is false) the
    backend's terms route as its resolver."""
    job = answer_claim(stand_in, with_keys(question_input(text, tiers), CORE_KEYS))
    api = JobsApi(stand_in.url, CREDENTIAL)
    return search.find_sources(
        job,
        search.question_input(job.input),
        embedder=retrieval_fixtures.RecordedOllama().embedder(),
        stores=lambda: local(spy),
        reader=api,
        log=TraceLog("test", job.trace_id),
        record_reader=api,
        resolver=api if resolver else None,
        terms_budget=budget,
    )


def answer_claim(stand_in: StandIn, job_input: dict[str, Any]) -> ClaimedJob:
    """The claim of an answer job (`question.answer`, the only kind the terms route answers) with this input."""
    job_id = stand_in.offer("question.answer", job_input, new_trace_id())
    answer = JobsApi(stand_in.url, CREDENTIAL).claim(UUID(job_id), new_trace_id())
    assert answer.job is not None
    return answer.job


def terms_requests(stand_in: StandIn) -> list[dict[str, str]]:
    return [item for item in stand_in.requests if item["path"].endswith("/terms")]


@pytest.mark.parametrize("pair", PAIRS, ids=[pair.key for pair in PAIRS])
def test_a_portuguese_term_finds_its_english_record_among_the_answers_records(
    stand_in: StandIn, srd_records: SrdRecords, pair: retrieval_fixtures.FixtureTermPair
) -> None:
    serve_srd_records(stand_in, srd_records)
    # The backend resolves the term by its name: its name and every alias (the GM merged the English name in), and the
    # types the question names. "bola de fogo" names no record, so no record id comes back.
    stand_in.terms = {"recordTypes": pair.record_types, "names": [pair.term, *pair.aliases], "records": []}

    found = resolved_sources(stand_in, srd_records.spy, pair.question, [tier("system", [SRD])])

    # Among the answer's records, and with the names in the keyword query it ranks first (the embedding alone already
    # finds each, measured 2026-11-26, but put "Marca Congelante" and "Visão no Escuro" second).
    records = [item.record_id for item in found.records]
    assert srd_records.ids[pair.expected] in records
    assert records[0] == srd_records.ids[pair.expected]
    assert len(found.records) <= search.RECORD_LIMIT
    assert len(terms_requests(stand_in)) == 1


def test_the_fixed_pairs_cover_types_and_aliases_and_keep_the_existing_fixtures() -> None:
    assert len(PAIRS) >= 5
    assert {pair.expected for pair in PAIRS} <= {item.key for item in PASSAGES if item.srd}
    assert any(pair.record_types for pair in PAIRS)
    recorded = retrieval_fixtures.recorded()
    assert all(embedding.query_input(pair.question) in recorded for pair in PAIRS)
    assert list(recorded) == retrieval_fixtures.inputs()


def test_resolved_names_join_the_keyword_query_types_get_one_more_records_query_and_records_come_first(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_srd_records(stand_in, srd_records)
    pair = next(item for item in PAIRS if item.key == "t-bola-de-fogo")
    sun_blade = srd_records.ids["srd-sun-blade"]
    names = [pair.term, *pair.aliases]
    stand_in.terms = {"recordTypes": ["spell", "talento"], "names": names, "records": [sun_blade.upper()]}
    tiers = [tier("campaign", [PT]), tier("system", [SRD])]
    before = len(srd_records.spy.queries)

    found = resolved_sources(stand_in, srd_records.spy, pair.question, tiers)

    queries = srd_records.spy.queries[before:]
    # Per tier: the passages query, the records query, then one records query of the resolved types the scope has
    # (`talento` is not one of its keys, so only `spell`).
    assert len(queries) == 6
    for typed, sources in ((queries[2], [PT]), (queries[5], [SRD])):
        assert typed["query_filter"] == models.Filter(
            must=[
                models.FieldCondition(key="owner", match=models.MatchValue(value=OWNER)),
                models.FieldCondition(key="source", match=models.MatchAny(any=sources)),
                models.FieldCondition(key="record_type", match=models.MatchAny(any=["spell"])),
            ]
        )
        assert typed["limit"] == search.RECORD_LIMIT
    # The keyword query holds the question's tokens and the names' tokens, each once.
    sparse = next(prefetch for prefetch in queries[0]["prefetch"] if prefetch.using == "sparse").query
    expected = keywords.query_vector("\n".join([pair.question, *names]), KEY)
    assert sparse.indices == expected.indices
    assert set(keywords.query_vector("Fireball", KEY).indices) <= set(sparse.indices)
    assert set(keywords.query_vector(pair.question, KEY).indices) < set(sparse.indices)
    # The named record comes first, of the tier the backend labels it, then the records search's; Fireball among them.
    records = [item.record_id for item in found.records]
    assert records[0] == sun_blade
    assert found.records[0].tier == "system"
    assert srd_records.ids["srd-fireball"] in records
    assert len(records) == len(set(records))
    assert records_requests(stand_in)[-1] == records
    # Lines carry counts and seconds, never a name.
    out = capsys.readouterr().out
    lines = log_lines(out)
    resolved = [line for line in lines if line["event"] == "retrieval.terms_resolved"]
    assert resolved == [resolved[0]]
    assert (resolved[0]["recordTypes"], resolved[0]["names"], resolved[0]["records"]) == (2, 2, 1)
    done = [line for line in lines if line["event"] == "retrieval.search_done"][-1]
    assert isinstance(done["termsSeconds"], float)
    assert done["resolvedRecords"] == 1
    for name in names:
        assert name not in out


def test_the_spell_query_ranks_the_resolved_type_with_rrf_adding_scores() -> None:
    found = [store.Found("a", 0.5, True), store.Found("b", 0.4, True), store.Found("c", 0.3, True)]
    typed = [store.Found("c", 0.5, True), store.Found("d", 0.45, True)]

    merged = search.merge_records(found, typed, 3)

    assert [item.passage_id for item in merged] == ["c", "a", "d"]
    assert merged[0].score == pytest.approx(0.8)
    assert all(item.record for item in merged)
    assert search.merge_records(found, [], 2) == found[:2]


@pytest.mark.parametrize("case", ["empty", "not_found", "down", "refused", "invalid", "late"])
def test_a_resolution_that_gives_nothing_leaves_the_queries_and_the_sources_exactly_as_before(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    serve_srd_records(stand_in, srd_records)
    # A question that names no term of the system ("Como funciona a iniciativa?" in the story's matrix).
    text = QUESTIONS["q-pt-falling"].question
    tiers = [tier("system", [SRD])]
    before = len(srd_records.spy.queries)
    plain = resolved_sources(stand_in, srd_records.spy, text, tiers, resolver=False)
    plain_queries = srd_records.spy.queries[before:]
    capsys.readouterr()
    stand_in.terms = {"recordTypes": [], "names": [], "records": []}
    if case == "not_found":
        stand_in.terms = None
    elif case in ("down", "refused"):
        stand_in.terms_status = 503 if case == "down" else 403
    elif case == "invalid":
        stand_in.terms = {"recordTypes": ["Not A Key"], "names": ["x"], "records": []}
    elif case == "late":
        stand_in.terms = {"recordTypes": ["spell"], "names": ["Fireball"], "records": []}
        # Far longer than the budget and than the rest of the search on a loaded machine (the stand-in lets the
        # held-back answer go when the test ends): the bound below is no race.
        stand_in.terms_delay = LATE_TERMS_SECONDS
    before = len(srd_records.spy.queries)

    started = time.monotonic()
    found = resolved_sources(stand_in, srd_records.spy, text, tiers, budget=0.2)
    took = time.monotonic() - started

    assert srd_records.spy.queries[before:] == plain_queries
    assert found == plain
    lines = log_lines(capsys.readouterr().out)
    done = [line for line in lines if line["event"] == "retrieval.search_done"][-1]
    assert isinstance(done["termsSeconds"], float)
    unavailable = [line for line in lines if line["event"] == search.TERMS_UNAVAILABLE]
    if case == "empty":
        assert unavailable == []
        assert [line["records"] for line in lines if line["event"] == "retrieval.terms_resolved"] == [0]
    else:
        assert len(unavailable) == 1
        expected = {"not_found": 404, "down": 503, "refused": 403, "invalid": 200, "late": 0}[case]
        assert unavailable[0]["status"] == expected
        assert unavailable[0]["level"] == "WARN"
    if case == "late":
        # Not waited for past the budget: the answer goes on without it, and the budget waited is its time.
        assert took < LATE_TERMS_SECONDS
        assert unavailable[0]["reason"] == "timeout"
        assert done["termsSeconds"] == unavailable[0]["termsSeconds"] == 0.2


def test_a_transport_failure_of_the_terms_call_leaves_the_search_as_before(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_srd_records(stand_in, srd_records)
    text = QUESTIONS["q-pt-falling"].question
    tiers = [tier("system", [SRD])]
    plain = resolved_sources(stand_in, srd_records.spy, text, tiers, resolver=False)
    job = answer_claim(stand_in, with_keys(question_input(text, tiers), CORE_KEYS))
    api = JobsApi(stand_in.url, CREDENTIAL)

    class Broken:
        def terms(self, job: ClaimedJob) -> Any:
            raise httpx.ConnectError("refused")

    capsys.readouterr()
    found = search.find_sources(
        job,
        search.question_input(job.input),
        embedder=retrieval_fixtures.RecordedOllama().embedder(),
        stores=lambda: local(srd_records.spy),
        reader=api,
        log=TraceLog("test", job.trace_id),
        record_reader=api,
        resolver=Broken(),
    )

    assert found == plain
    unavailable = [line for line in log_lines(capsys.readouterr().out) if line["event"] == search.TERMS_UNAVAILABLE]
    assert unavailable[0]["reason"] == "transport:ConnectError"


def test_a_refused_records_read_with_named_records_reads_the_found_ones_alone(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_srd_records(stand_in, srd_records)
    text = QUESTIONS["q-pt-falling"].question
    tiers = [tier("system", [SRD])]
    plain = resolved_sources(stand_in, srd_records.spy, text, tiers, resolver=False)
    # A record that left the scope since the terms were resolved: the backend refuses the whole read.
    gone = str(uuid.uuid4())
    stand_in.terms = {"recordTypes": [], "names": [], "records": [gone]}
    capsys.readouterr()

    found = resolved_sources(stand_in, srd_records.spy, text, tiers)

    assert found == plain
    assert records_requests(stand_in)[-2][0] == gone
    assert gone not in records_requests(stand_in)[-1]
    lines = log_lines(capsys.readouterr().out)
    unavailable = [line for line in lines if line["event"] == search.TERMS_UNAVAILABLE]
    assert (unavailable[0]["reason"], unavailable[0]["code"], unavailable[0]["retry"]) == (
        "records",
        "scope.passage_refused",
        False,
    )
    assert "status" not in unavailable[0]
    # The named record was let go: none counts as handed.
    done = [line for line in lines if line["event"] == "retrieval.search_done"][-1]
    assert (done["resolvedRecords"], done["resolvedLeftOut"]) == (0, 1)


def test_at_most_the_resolved_limit_of_named_records_is_read_and_the_rest_counted(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_srd_records(stand_in, srd_records)
    named = list(srd_records.ids.values())
    stand_in.terms = {"recordTypes": [], "names": [], "records": named}

    found = resolved_sources(stand_in, srd_records.spy, QUESTIONS["q-pt-falling"].question, [tier("system", [SRD])])

    # The named ones first, then the found ones, at most `RESOLVED_LIMIT` in all: the prompt holds no more records.
    records = [item.record_id for item in found.records]
    assert records == named[: search.RESOLVED_LIMIT]
    done = [line for line in log_lines(capsys.readouterr().out) if line["event"] == "retrieval.search_done"][-1]
    assert (done["resolvedRecords"], done["resolvedLeftOut"]) == (search.RESOLVED_LIMIT, 15 - search.RESOLVED_LIMIT)


def test_a_library_search_never_resolves_terms(stand_in: StandIn, srd_records: SrdRecords) -> None:
    serve_fixtures(stand_in)
    stand_in.terms = {"recordTypes": ["spell"], "names": ["Fireball"], "records": []}

    library_search(stand_in, Library(srd_records.spy), "Fire damage", [tier("system", [SRD])])

    assert terms_requests(stand_in) == []


@pytest.mark.parametrize(
    "answer",
    [
        TermsAnswer(200, ["spell"], ["x"], ["not-a-uuid"]),
        TermsAnswer(200, ["spell"], ["x"], [str(uuid.uuid4())] * (search.MAX_TERM_RECORDS + 1)),
        TermsAnswer(200, None, ["x"], []),
        TermsAnswer(200, ["spell"], [5], []),  # type: ignore[list-item]
        TermsAnswer(404, code="request.not_found"),
    ],
)
def test_a_terms_answer_out_of_the_contract_is_none(answer: TermsAnswer) -> None:
    class Resolver:
        def terms(self, job: ClaimedJob) -> TermsAnswer:
            return answer

    resolution = search._resolve(Resolver(), fake_job())

    assert resolution.terms is None
    assert resolution.reason
    assert resolution.status == answer.status
    assert resolution.seconds >= 0


def test_terms_seconds_is_the_term_calls_own_time(
    stand_in: StandIn, srd_records: SrdRecords, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_srd_records(stand_in, srd_records)
    stand_in.terms = {"recordTypes": [], "names": [], "records": []}
    stand_in.terms_delay = 1.0

    started = time.monotonic()
    resolved_sources(stand_in, srd_records.spy, QUESTIONS["q-pt-falling"].question, [tier("system", [SRD])])
    took = time.monotonic() - started

    lines = log_lines(capsys.readouterr().out)
    done = [line for line in lines if line["event"] == "retrieval.search_done"][-1]
    resolved = next(line for line in lines if line["event"] == "retrieval.terms_resolved")
    seconds = done["termsSeconds"]
    assert isinstance(seconds, float)
    assert seconds == resolved["termsSeconds"]
    # No fixed upper bound (a loaded machine is slow): the call held back for the delay, within the search's own time.
    assert 1.0 <= seconds <= took
    # The embedding (recorded, instant) is timed on its own: it does not hold the delay.
    embed = done["embedSeconds"]
    assert isinstance(embed, float)
    assert embed < 1.0


# --- Story 5.5 part A: an artifact overrides a system record

HOUSE = "0195a3c0-0000-7000-8000-00000000a5a1"  # an artifact of the campaign (its own source, as the backend lists it)


def serve_override(stand_in: StandIn, lib: RecordLibrary) -> str:
    """The backend's marks: the campaign's artifact `HOUSE` overrides the SRD's Fireball record; its id."""
    fireball = lib.spells["srd-fireball"]
    stand_in.records[fireball] = dataclasses.replace(stand_in.records[fireball], overridden_by=HOUSE)
    stand_in.records[HOUSE] = StandInRecord(HOUSE, "spell", "Bola de Fogo (casa)", [("Dano", "6d6")], 1, [], fireball)
    return fireball


def test_an_overridden_record_brings_its_artifact_just_before_it_in_one_more_read(
    stand_in: StandIn, with_records: RecordLibrary, capsys: pytest.CaptureFixture[str]
) -> None:
    serve_fixtures(stand_in)
    serve_records(stand_in, with_records)
    fireball = serve_override(stand_in, with_records)
    tiers = [tier("campaign", [HOUSE]), tier("system", [SRD])]

    found = find_sources(stand_in, Library(with_records.spy), SEARCHES["s-fire-damage"].query, tiers)

    records = [item.record_id for item in found.records]
    assert records.index(HOUSE) == records.index(fireball) - 1
    house = found.records[records.index(HOUSE)]
    assert (house.tier, house.overrides, house.overridden_by) == ("campaign", fireball, None)
    assert found.records[records.index(fireball)].overridden_by == HOUSE
    # The search found the record, never the artifact: it is read in one more call, of its id alone.
    reads = records_requests(stand_in)
    assert len(reads) == 2
    assert HOUSE not in reads[0]
    assert reads[1] == [HOUSE]
    lines = [line for line in log_lines(capsys.readouterr().out) if line["event"] == "answer.overrides_read"]
    assert [(line["read"], line["overrides"]) for line in lines] == [(1, 1)]


def _read(record_id: str, tier_name: str, *, overrides: str | None = None, by: str | None = None) -> ReadRecord:
    return ReadRecord(record_id, tier_name, "spell", 1, "x", [RecordField("a", "b")], [], overrides, by)


def _job() -> ClaimedJob:
    now = datetime.now(UTC)
    return ClaimedJob(uuid.uuid4(), uuid.uuid4(), 1, now, now, "question.answer", {}, new_trace_id(), "g" * 43)


class _Reader:
    """A records reader that answers each id it is asked as a campaign record, and counts its calls."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def records(self, job: ClaimedJob, ids: list[str]) -> RecordsAnswer:
        self.calls.append(list(ids))
        return RecordsAnswer(200, [_read(record_id, "campaign", overrides="r") for record_id in ids])


def test_a_handed_overrider_moves_before_its_record_and_a_read_without_marks_asks_nothing_more() -> None:
    reader = _Reader()
    job = _job()
    log = TraceLog("test", job.trace_id)
    plain = [_read("a", "system"), _read("b", "system")]

    assert search.with_overriders(reader, job, plain, job_id="j", log=log) == plain
    # Handed after its record: moved just before it, and read no more.
    handed = [_read("x", "system"), _read("r", "system", by="art"), _read("art", "campaign", overrides="r")]
    ordered = search.with_overriders(reader, job, handed, job_id="j", log=log)
    assert [item.record_id for item in ordered] == ["x", "art", "r"]
    assert reader.calls == []
    # Not handed: read once, even when it overrides two records it leads the first.
    missing = [_read("r1", "system", by="art"), _read("y", "system"), _read("r2", "system", by="art")]
    ordered = search.with_overriders(reader, job, missing, job_id="j", log=log)
    assert [item.record_id for item in ordered] == ["art", "r1", "y", "r2"]
    assert reader.calls == [["art"]]


def test_an_overriding_artifact_the_backend_refuses_or_leaves_out_drops_the_mark_and_the_answer_goes_on(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Gone(_Reader):
        def records(self, job: ClaimedJob, ids: list[str]) -> RecordsAnswer:
            self.calls.append(list(ids))
            return RecordsAnswer(200, [])

    class Refused(_Reader):
        def records(self, job: ClaimedJob, ids: list[str]) -> RecordsAnswer:
            self.calls.append(list(ids))
            return RecordsAnswer(403, None, "scope.passage_refused")

    job = _job()
    for reader, code in ((Gone(), search.RECORDS_UNAVAILABLE), (Refused(), "scope.passage_refused")):
        read = [_read("x", "system"), _read("r", "system", by="art"), _read("y", "system", by="kept")]
        read.append(_read("kept", "campaign", overrides="y"))

        ordered = search.with_overriders(reader, job, read, job_id="j", log=TraceLog("test", job.trace_id))

        assert reader.calls == [["art"]]
        # The record whose artifact was not read answers alone, unmarked; the handed overrider still leads its record.
        assert [(item.record_id, item.overridden_by) for item in ordered] == [
            ("x", None),
            ("r", None),
            ("kept", None),
            ("y", "kept"),
        ]
        lines = [line for line in log_lines(capsys.readouterr().out) if line["event"] == search.OVERRIDES_UNAVAILABLE]
        assert [(line["missing"], line["code"]) for line in lines] == [(1, code)]


# --- Story 10.4: a tier of another owner's sources (the sample library), internal contract 1.32.0

SAMPLE_OWNER = "0195a3c0-0000-7000-8000-0000000000ac"
SAMPLE_KEY = bytes(range(32, 64))


def sample_library() -> Library:
    """The Portuguese passages indexed for the owner under its key, and the SRD passages for the sample library's
    reserved owner under that owner's key; copies of the SRD under the owner (its key) are out of every scope."""
    client = QdrantClient(":memory:")
    passages = store.PassageStore(client)
    passages.ensure_collection()
    vectors = retrieval_fixtures.RecordedOllama().embedder().embed([(item.section, item.text) for item in PASSAGES])
    points: list[store.Point] = []
    outside: set[str] = set()
    for item, vector in zip(PASSAGES, vectors, strict=True):
        if item.srd:
            sparse = keywords.keyword_vector(item.keywords, SAMPLE_KEY)
            points.append(
                store.Point(item.passage_id, vector.vector, sparse, SAMPLE_OWNER, SRD, "rulebook", item.page, None)
            )
            copy_id = str(uuid.uuid4())
            outside.add(copy_id)
            own = keywords.keyword_vector(item.keywords, KEY)
            points.append(store.Point(copy_id, vector.vector, own, OWNER, SRD, "rulebook", item.page, None))
        else:
            sparse = keywords.keyword_vector(item.keywords, KEY)
            points.append(store.Point(item.passage_id, vector.vector, sparse, OWNER, PT, "rulebook", item.page, None))
    passages.upsert(points)
    return Library(Spy(client), outside)


def sample_tier(sources: list[str]) -> dict[str, Any]:
    return {**tier("system", sources), "owner": SAMPLE_OWNER, "tokenKey": base64.b64encode(SAMPLE_KEY).decode()}


def owner_of(query: dict[str, Any]) -> str:
    must = query["query_filter"].must
    return str(next(item.match.value for item in must if item.key == "owner"))


def test_a_tier_of_the_sample_library_is_searched_as_its_owner_with_its_key_and_the_others_as_the_askers(
    stand_in: StandIn,
) -> None:
    serve_fixtures(stand_in)
    lib = sample_library()
    asked = QUESTIONS["q-pt-exhaustion"].question

    handed = find(stand_in, lib, asked, [tier("campaign", [PT]), sample_tier([SRD])])

    queries = lib.spy.queries
    assert [owner_of(query) for query in queries] == [OWNER, SAMPLE_OWNER]
    # One keyword vector per key: the sample tier's sparse prefetch is the question keyed with the sample owner's key.
    sparse = [next(prefetch.query for prefetch in query["prefetch"] if prefetch.using == "sparse") for query in queries]
    own, sample = (keywords.query_vector(asked, key) for key in (KEY, SAMPLE_KEY))
    assert sparse[0].indices == own.indices
    assert sparse[1].indices == sample.indices
    assert sparse[0].indices != sparse[1].indices
    tiers = {item.passage_id: item.tier for item in handed}
    assert BY_KEY["srd-exhaustion"].passage_id in tiers
    assert tiers[BY_KEY["srd-exhaustion"].passage_id] == "system"
    assert lib.outside_ids.isdisjoint(tiers)


def sources_of(query: dict[str, Any]) -> list[str]:
    must = query["query_filter"].must
    return list(next(item.match.any for item in must if item.key == "source"))


def is_records_query(query: dict[str, Any]) -> bool:
    must_not: object = query["query_filter"].must_not
    return must_not == [models.IsEmptyCondition(is_empty=models.PayloadField(key="record_type"))]


def test_with_a_record_reader_every_query_of_the_sample_tier_records_included_is_its_owners(
    stand_in: StandIn,
) -> None:
    serve_fixtures(stand_in)
    lib = sample_library()

    find_sources(stand_in, lib, QUESTIONS["q-pt-exhaustion"].question, [tier("campaign", [PT]), sample_tier([SRD])])

    queries = lib.spy.queries
    system = [query for query in queries if sources_of(query) == [SRD]]
    campaign = [query for query in queries if sources_of(query) == [PT]]
    assert len(system) + len(campaign) == len(queries)
    # The passages query and the records-only query of each tier.
    assert [is_records_query(query) for query in system] == [False, True]
    assert [is_records_query(query) for query in campaign] == [False, True]
    assert {owner_of(query) for query in system} == {SAMPLE_OWNER}
    assert {owner_of(query) for query in campaign} == {OWNER}
    for query in system:
        assert all(
            models.FieldCondition(key="owner", match=models.MatchValue(value=SAMPLE_OWNER)) in prefetch.filter.must
            for prefetch in query["prefetch"]
        )


def test_without_its_own_owner_a_tier_is_the_askers_as_before(stand_in: StandIn) -> None:
    serve_fixtures(stand_in)
    lib = sample_library()
    for copy_id in lib.outside_ids:
        stand_in.passages[copy_id] = StandInPassage(SRD, "A copy.", ["Copy"], 1)

    handed = find(stand_in, lib, QUESTIONS["q-pt-exhaustion"].question, [tier("campaign", [PT]), tier("system", [SRD])])

    assert [owner_of(query) for query in lib.spy.queries] == [OWNER, OWNER]
    # The SRD the asker holds is only the copies: never the sample owner's points.
    srd = {item.passage_id for item in PASSAGES if item.srd}
    assert srd.isdisjoint(item.passage_id for item in handed)


@pytest.mark.parametrize(
    "extra",
    [
        {"owner": SAMPLE_OWNER},
        {"tokenKey": base64.b64encode(SAMPLE_KEY).decode()},
        {"owner": "not-a-uuid", "tokenKey": base64.b64encode(SAMPLE_KEY).decode()},
        {"owner": SAMPLE_OWNER, "tokenKey": base64.b64encode(b"short").decode()},
        {"owner": SAMPLE_OWNER, "tokenKey": "%%%"},
        {"owner": SAMPLE_OWNER, "tokenKey": 7},
    ],
)
def test_a_tier_owner_without_its_key_or_malformed_is_refused(extra: dict[str, Any]) -> None:
    raw = question_input("Vorpal Sword", [{**tier("system", [SRD]), **extra}])

    with pytest.raises(search.InputInvalid):
        search.question_input(raw)


def test_a_tier_owner_and_key_are_read_and_never_printed() -> None:
    checked = search.question_input(question_input("Vorpal Sword", [tier("campaign", [PT]), sample_tier([SRD])]))

    campaign, system = checked.tiers
    assert campaign.owner is None
    assert campaign.token_key is None
    assert campaign.owner_or(OWNER) == OWNER
    assert campaign.key_or(KEY) == KEY
    assert system.owner == SAMPLE_OWNER
    assert system.token_key == SAMPLE_KEY
    assert system.owner_or(OWNER) == SAMPLE_OWNER
    assert system.key_or(KEY) == SAMPLE_KEY
    assert base64.b64encode(SAMPLE_KEY).decode() not in repr(checked)
    assert repr(SAMPLE_KEY) not in repr(system)


# ---- a further pass compares the tiers


BOOK, NOTES = "01981d58-0000-7000-8000-0000000000c1", "01981d58-0000-7000-8000-0000000000c2"


def near_library(directions: dict[str, tuple[str, float]]) -> Spy:
    """Passages of two sources, each `(source, similarity)` with the question's vector: the first axis."""
    client = QdrantClient(":memory:")
    passages = store.PassageStore(client)
    passages.ensure_collection()
    points = []
    for page, (passage_id, (source, similarity)) in enumerate(directions.items(), start=1):
        vector = [0.0] * embedding.DIMENSIONS
        vector[0], vector[page] = similarity, math.sqrt(1 - similarity**2)
        sparse = keywords.keyword_vector("ladder" if source == NOTES else "armor", KEY)
        points.append(store.Point(passage_id, vector, sparse, OWNER, source, None, page, None))
    passages.upsert(points)
    return Spy(client)


def numbered(first: int, count: int) -> list[str]:
    return [f"01981d58-0000-7000-8000-{number:012d}" for number in range(first, first + count)]


class Asked:
    """An embedder whose question is the first axis."""

    def embed_query(self, _question: str) -> list[float]:
        return [1.0] + [0.0] * (embedding.DIMENSIONS - 1)


def further_pass(
    stand_in: StandIn, spy: Any, tiers: list[dict[str, Any]], deeper: search.Deeper | None = None
) -> list[str]:
    job = claim(stand_in, question_input("armor ladder", tiers))
    found = search.find_guidance(
        job,
        search.question_input(job.input),
        "armor ladder",
        search.Sources([]),
        embedder=Asked(),  # type: ignore[arg-type]
        stores=lambda: local(spy),
        reader=JobsApi(stand_in.url, CREDENTIAL),
        log=TraceLog("test", job.trace_id),
        deeper=deeper,
    )
    return [item.passage_id for item in found.passages]


def serve(stand_in: StandIn, similar: dict[str, tuple[str, float]], asked: str = "") -> None:
    stand_in.credential = CREDENTIAL
    for passage_id, (source, _) in similar.items():
        text = "The asked table" if passage_id == asked else f"Passage {passage_id}"
        stand_in.passages[passage_id] = StandInPassage(source, text, ["Part"], 1)


BOTH = [tier("campaign", [NOTES]), tier("system", [BOOK])]


@pytest.mark.parametrize("sure", [None, 4])
def test_a_further_pass_takes_on_rank_only_what_is_near_beside_every_tier(
    stand_in: StandIn, capsys: pytest.CaptureFixture[str], sure: int | None
) -> None:
    # The book answers the question; of the notes, one does too, two are far, and one of those is asked for.
    book, (near, far, asked) = numbered(1, 30), numbered(100, 3)
    similar = dict.fromkeys(book, (BOOK, 0.8)) | {near: (NOTES, 0.5), far: (NOTES, 0.3), asked: (NOTES, 0.1)}
    spy = near_library(similar)
    serve(stand_in, similar, asked)
    deeper = None if sure is None else search.Deeper(lambda item: "asked" in item.text, sure=sure, most=12)

    both = further_pass(stand_in, spy, BOTH, deeper)

    # Thirty nearer passages of the book take nothing from the note that answers too: no place runs out.
    assert both[0] == near
    assert far not in both
    # What the pass looks for by name or by table is kept however far its meaning is.
    assert (asked in both) is (sure is not None)
    assert len(set(both) & set(book)) == search.GUIDANCE_LIMIT
    line = next(line for line in log_lines(capsys.readouterr().out) if line["event"] == "retrieval.guidance_done")
    assert line["far"] == 2
    # With one tier there is nothing to compare: the notes alone give what they have.
    assert set(further_pass(stand_in, spy, [tier("campaign", [NOTES]), tier("system", [])])) == {near, far, asked}


def test_a_comparison_that_fails_costs_nothing_the_searches_found(
    stand_in: StandIn, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (right,), (far,) = numbered(1, 1), numbered(100, 1)
    similar = {right: (BOOK, 0.8), far: (NOTES, 0.1)}
    spy = near_library(similar)
    serve(stand_in, similar)
    assert further_pass(stand_in, spy, BOTH) == [right]

    def down(*_args: Any, **_options: Any) -> dict[str, float]:
        raise store.StoreFailed

    monkeypatch.setattr(store.PassageStore, "similarities", down)
    capsys.readouterr()
    assert set(further_pass(stand_in, spy, BOTH)) == {right, far}
    assert any(line["event"] == search.NEAR_UNAVAILABLE for line in log_lines(capsys.readouterr().out))


def test_the_similarity_of_a_passage_is_told_only_within_the_owners_sources() -> None:
    (right,), (other,) = numbered(1, 1), numbered(100, 1)
    client = near_library({right: (BOOK, 0.8), other: (NOTES, 0.4)})
    passages = store.PassageStore(client)  # type: ignore[arg-type]
    vector = Asked().embed_query("")
    assert passages.similarities(OWNER, [BOOK], vector, [right, other]) == {right: pytest.approx(0.8)}
    assert passages.similarities(OTHER_OWNER, [BOOK, NOTES], vector, [right, other]) == {}
    asked = len(client.queries)
    assert passages.similarities(OWNER, [], vector, [right]) == passages.similarities(OWNER, [BOOK], vector, []) == {}
    assert len(client.queries) == asked


def test_a_passage_still_being_indexed_is_never_far(stand_in: StandIn) -> None:
    book, (waiting,) = numbered(1, 3), numbered(100, 1)
    similar = dict.fromkeys(book, (BOOK, 0.8))
    serve(stand_in, similar)
    stand_in.passages[waiting] = StandInPassage(NOTES, "The ladder rule", ["Part"], 1)
    tiers = [tier("campaign", [NOTES], [waiting]), tier("system", [BOOK])]
    assert further_pass(stand_in, near_library(similar), tiers)[0] == waiting
