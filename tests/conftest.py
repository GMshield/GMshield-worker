"""Shared fixtures: a local HTTP stand-in for the backend's internal API, and log capture.

The stand-in answers `GET /internal/v1/version` and, since Story 1.12, the job routes, with a
small model of the backend's rules: a job offered with `offer()` can be claimed once (201, then
409 `job.claimed` while the claim lives, 409 `job.not_offered` once it ended), a renewal or an
outcome needs the live claim's grant (else 403 `job.grant_refused`). `claim_status`,
`renew_status` and `outcome_status` force an answer instead (for example 503); `credential`, when
set, is required as `Authorization: Bearer` on every route.

Since Story 1.15 it also serves a claimed job's files: `GET .../inputs/{name}` answers the bytes
`offer(inputs=...)` gave for that name (404 for another name), and `POST .../outputs` keeps the body
in `outputs` under a new id and answers `{fileId, size, sha256}`; both need the live claim's grant.
`output_status` forces the output's answer, and `wrong_sha256` makes the answer's hash wrong.
A failed outcome with `retry: false` ends the job at once, as the backend does. A done `ingestion`
outcome is checked against the backend's rules for a step report (`ingestion_result_valid`) and
answered 400 `job.result_invalid` otherwise, so a renamed field fails the worker's tests. Since Story 1.18 that
includes a next step over every text file (`input: "texts"`), and the passages and outline a report carries; since
Story 1.19, the page views (`pageViews`), each picture an output of this job. Since Story 2.1 a claim's body, when
it has one, must state a recipe as the backend reads it (else 400), and each one is kept in `stated_recipes`; a done
`index.change` outcome must report `indexRecipe` (`index_result_valid`), and since Story 10.6 part A a done
`index.count` one its `counts` as the backend reads them (`count_result_valid`). An index change's passages are an
input like any other (`offer(inputs={"passages": ...})`).

Since Story 2.3 (contract 1.8.0) it serves `POST .../passages` as the backend's scope does: 1 to 100 ids (else 400
`job.passages_invalid`), each a passage of `passages` (`StandInPassage`) whose source is in one of the job input's
`tiers`, else 403 `scope.passage_refused` with nothing returned; each answered once, in the order asked, labelled
with the tier whose sources hold it. `passages_status` forces a refusal with `passages_code` instead. Since contract
1.39.0 it serves `POST .../passages/sections` from `sections`, the sections a test names (404 without them), and since
1.42.0 `POST .../passages/chapters` from `chapters` the same way (1 to 4 ids).

Since Story 4.3 part C (contract 1.19.0) it serves `POST .../records` the same way over `records` (`StandInRecord`:
1 to 100 ids, else 400 `job.records_invalid`; any id not a record of a tier's source 403 `scope.passage_refused`, a
passage's id included), each with its tier, type key, name, fields, page and section path; `records_status` forces a
refusal with `records_code`. A citation event names exactly one of `passageId` and `recordId`.

Since Story 2.10 (contract 1.9.0) a claim may state `providers` (at most 8 words of `[a-z0-9-]{1,32}`, else 400), each
list kept in `stated_providers`. A job offered with `model=` calls a model: its claim answers that `model`, unless the
worker did not state its provider, when the job ends `failed` with `job.provider_unavailable` (`ended_code`), no
attempt used, and the claim is answered 409 `job.not_offered`, as the backend does.

Since Story 2.4 (contract 1.10.0) it serves `POST .../events` as the backend does: a batch number from 1 per claim, a
repeated number accepted and recorded once, a gap 409 `job.batch_out_of_order`; each accepted batch is kept in
`batches` under its job (`{claimId, batch, events, usage}`), and each call's usage once in `usage` by call id.
`events_status` forces an answer (for example 503) `events_failures` times (or always when `None`). A failed outcome of
a job with an accepted batch holding an event ends it at once (no splice), as the backend does.

Since Story 2.6 (contract 1.11.0) a usage may say `estimated` (a boolean, else 400). `stop_after` plays the GM's stop:
once a job has that many accepted batches, every later batch of it stores no event, only its usage, and is answered
`{"stop": true}`, as the backend does after a stop.

Since contract 1.37.0 a done outcome of `question.answer`, `content.draft` or `conversation.turn` may carry
`conversationSummary` in its result: the stand-in checks it as the backend does (`summary_verdict`) and keeps what it
did with it in the job's `summaries` (`stored`, or `malformed` or `stale` for one it ignored). It never refuses the
outcome for it.

Since contract 1.12.0 it serves `PUT /internal/v1/index-recipe` as the backend does: a body `{indexRecipe}` with a
recipe as the backend reads it is answered 204 and kept in `recipe_statements`; anything else 400 `request.invalid`.
`recipe_status` forces an answer (for example 503).

Since contract 1.14.0 (Story 3.7) an event may be a `tier` mark: `{type, tier, offset}` with a tier word and an offset
from 0, and no other field, else 400 `job.events_invalid`, as the backend does. Since contract 1.15.0 (Story 3.8) the
tier word may be `model`. Unlike the backend, the stand-in keeps a `model` mark whatever the input's `modelKnowledge`,
so a test sees every mark the worker posts.

Since contract 1.38.0 the tier word may be `own` (a part that holds the GM's own content), but only for a job whose
input carries `ownContent: true`: for any other job the stand-in answers 400 `job.events_invalid`, as a backend before
1.38.0 does, so a worker that posts the word to such a backend fails its test. `silent(job_id)` is the backend's rule
for a turn that ended `done` and was not stopped (`TurnEvents.silent`): no citation stored, no `model` mark with the
input's `modelKnowledge` on, and no `own` mark. The stand-in keeps every citation the worker posts (the backend drops
one out of scope), so a test of the rule cites only what the job was handed. Contract 1.40.0: the word `roll` (the text
holds rolled dice) follows the same rule, for an input that carries `rolls: true`.

Since contract 1.17.0 (Story 4.2) a done `ingestion` outcome may name next `records` steps over the passages of their
pages (`input: "passages"`, only with the passages that report carries), and a records step's report must carry
`records` (and no other step's may): each a type of its claim input's `recordTypes`, a non-blank name, name/value
fields and 1 to 100 distinct ids, each a passage its `passages` input served, within the backend's limits. An outcome
may carry `usage` (at most 16, as an events batch's), each call's kept once in `usage` by call id.

`main.run` makes the process non-dumpable; an autouse fixture makes the test process dumpable again
after each test, so one test never changes what the next one sees in `/proc`.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import json
import re
import secrets
import ssl
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

PR_SET_DUMPABLE = 4
PIPELINE_VERSION = re.compile(r"[A-Za-z0-9._-]{1,32}")
CLAIMS = re.compile(r"/internal/v1/jobs/([0-9a-f-]{36})/claims")
CLAIM_ROUTE = re.compile(
    r"/internal/v1/jobs/([0-9a-f-]{36})/claims/([0-9a-f-]{36})/"
    r"(renewals|outcome|outputs|passages/sections|passages/chapters|passages|records|events|terms)"
)
INPUT_ROUTE = re.compile(r"/internal/v1/jobs/([0-9a-f-]{36})/claims/([0-9a-f-]{36})/inputs/([^/]+)")


@dataclass(frozen=True)
class Raw:
    """An answer's body sent as it is, with its content type."""

    body: bytes
    content_type: str = "application/octet-stream"


@dataclass
class StandInJob:
    job_id: str
    kind: str
    input: dict[str, Any]
    trace_id: str
    state: str = "offered"
    attempt: int = 0
    claim_id: str | None = None
    grant: str | None = None
    lapses_at: datetime | None = None
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    renewals: int = 0
    inputs: dict[str, bytes] = field(default_factory=dict)
    output_ids: set[str] = field(default_factory=set)
    model: dict[str, str] | None = None
    ended_code: str | None = None
    # Internal contract 1.37.0: what the backend did with each `conversationSummary` a done outcome carried, in order
    # (`summary_verdict`): `stored`, or the reason it was ignored.
    summaries: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StandInPassage:
    """A passage the backend holds: its source (a version id), text, section path and page."""

    source: str
    text: str
    section_path: list[str]
    page: int


@dataclass(frozen=True)
class StandInRecord:
    """A record the backend holds (Story 4.3 part C): its source (a version id), type key, name, fields (name, value)
    in order, first page and section path. Story 5.5 part A: the record it overrides and the artifact that overrides
    it (contract 1.27.0's `overrides` and `overriddenBy`), each sent only when set; an artifact's source is its own id,
    which the campaign tier lists, as the backend lists a campaign's artifacts."""

    source: str
    type: str
    name: str
    fields: list[tuple[str, str]]
    page: int
    section_path: list[str]
    overrides: str | None = None
    overridden_by: str | None = None


@dataclass
class StandIn:
    """Answers `GET /internal/v1/version` with `version`, or with `status` and a raw `body`."""

    version: str = "1.41.0"
    status: int = 200
    body: bytes | None = None
    requests: list[dict[str, str]] = field(default_factory=list)
    url: str = ""
    credential: str | None = None
    jobs: dict[str, StandInJob] = field(default_factory=dict)
    claim_status: int | None = None
    renew_status: int | None = None
    outcome_status: int | None = None
    renew_seconds: float = 30.0
    lapse_seconds: float = 90.0
    max_attempts: int = 3
    lock: threading.Lock = field(default_factory=threading.Lock)
    outputs: dict[str, bytes] = field(default_factory=dict)
    output_status: int | None = None
    wrong_sha256: bool = False
    stated_recipes: list[str | None] = field(default_factory=list)
    stated_providers: list[list[str] | None] = field(default_factory=list)
    passages: dict[str, StandInPassage] = field(default_factory=dict)
    passages_status: int | None = None
    passages_code: str = "scope.passage_refused"
    records: dict[str, StandInRecord] = field(default_factory=dict)
    records_status: int | None = None
    records_code: str = "scope.passage_refused"
    batches: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    usage: dict[str, dict[str, Any]] = field(default_factory=dict)
    events_status: int | None = None
    events_failures: int | None = None
    stop_after: int | None = None
    # Story 4.6: what `POST …/terms` answers an answer job: `{recordTypes, names, records}`; None answers 404, as a
    # backend before contract 1.23.0 does. `terms_status` forces a problem, `terms_delay` holds the answer back.
    terms: dict[str, Any] | None = None
    terms_status: int | None = None
    terms_delay: float = 0.0
    # Contract 1.39.0: the sections `POST …/passages/sections` answers, each the ids of a section's passages in reading
    # order (a passage in none is its own); None answers 404, as a backend before 1.39.0 does. `sections_status` forces
    # a problem, `sections_delay` holds the answer back.
    sections: list[list[str]] | None = None
    sections_status: int | None = None
    sections_delay: float = 0.0
    # Contract 1.42.0: the chapters `POST …/passages/chapters` answers, as `sections` does (1 to 4 ids); None answers
    # 404, as a backend before 1.42.0 does. `chapters_status` forces a problem.
    chapters: list[list[str]] | None = None
    chapters_status: int | None = None
    # Set when the stand-in stops serving: a held-back answer (`terms_delay`) is let go at once, so a long delay never
    # holds up a test's end or the caller's thread that still waits for it.
    released: threading.Event = field(default_factory=threading.Event)
    recipe_statements: list[str] = field(default_factory=list)
    recipe_status: int | None = None

    def silent(self, job_id: str) -> bool:
        """The backend's rule (`TurnEvents.silent`) for this job's turn once it ended `done` and was not stopped: true
        exactly when no citation was stored, no `model` mark with the input's `modelKnowledge` on, and no `own`
        (contract 1.38.0) or `roll` (contract 1.40.0) mark."""
        events = [event for batch in self.batches.get(job_id, []) for event in batch["events"]]
        tiers = {event["tier"] for event in events if event["type"] == "tier"}
        referenced = any(event["type"] == "citation" for event in events)
        model_part = self.jobs[job_id].input.get("modelKnowledge") is True and "model" in tiers
        return not referenced and not model_part and not tiers & {OWN_TIER_WORD, ROLL_TIER_WORD}

    def offer(
        self,
        kind: str = "probe",
        job_input: dict[str, Any] | None = None,
        trace_id: str | None = None,
        inputs: dict[str, bytes] | None = None,
        model: dict[str, str] | None = None,
    ) -> str:
        """Records an offered job, as the backend would before adding its message; returns its id. `model` makes it a
        kind that calls one (`{"provider", "model", "tier"}`)."""
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = StandInJob(job_id, kind, job_input or {}, trace_id or secrets.token_hex(16))
        self.jobs[job_id].inputs = dict(inputs or {})
        self.jobs[job_id].model = model
        return job_id

    def times(self) -> tuple[str, str, datetime]:
        now = datetime.now(UTC)
        lapses = now + timedelta(seconds=self.lapse_seconds)
        renew = now + timedelta(seconds=self.renew_seconds)
        return renew.isoformat().replace("+00:00", "Z"), lapses.isoformat().replace("+00:00", "Z"), lapses

    def job_requests(self, job_id: str) -> list[dict[str, str]]:
        return [request for request in self.requests if f"/jobs/{job_id}/" in request["path"]]


def problem(status: int, code: str) -> tuple[int, dict[str, Any]]:
    return status, {
        "type": f"urn:gmshield:problem:{code}",
        "title": "t",
        "status": status,
        "category": code.split(".", 1)[0],
        "code": code,
        "params": {},
        "traceId": "0" * 32,
    }


RECIPE = re.compile(r"[A-Za-z0-9._-]{1,32}")
PROVIDER = re.compile(r"[a-z0-9-]{1,32}")


def _providers_valid(providers: object) -> bool:
    if providers is None:
        return True
    return (
        isinstance(providers, list)
        and len(providers) <= 8
        and all(isinstance(item, str) and PROVIDER.fullmatch(item) for item in providers)
    )


def _claim_refused(job: StandInJob, providers: list[str] | None) -> tuple[int, dict[str, Any]] | None:
    """409 for a job that is claimed or not offered; a model kind's job without its provider stated ends failed."""
    if job.state == "running" and job.lapses_at is not None and job.lapses_at > datetime.now(UTC):
        return problem(409, "job.claimed")
    if job.state not in ("offered", "running"):
        return problem(409, "job.not_offered")
    if job.model is not None and job.model["provider"] not in (providers or []):
        job.state, job.ended_code = "failed", "job.provider_unavailable"
        return problem(409, "job.not_offered")
    return None


def _claim(state: StandIn, job_id: str, body: bytes) -> tuple[int, dict[str, Any]]:
    request = json.loads(body) if body else {}
    stated, providers = request.get("indexRecipe"), request.get("providers")
    recipe_valid = stated is None or (isinstance(stated, str) and RECIPE.fullmatch(stated) is not None)
    if not recipe_valid or not _providers_valid(providers):
        return problem(400, "request.invalid")
    state.stated_recipes.append(stated)
    state.stated_providers.append(providers)
    if state.claim_status is not None:
        return problem(state.claim_status, "server.unavailable")
    job = state.jobs.get(job_id)
    if job is None:
        return problem(404, "request.not_found")
    refused = _claim_refused(job, providers)
    if refused is not None:
        return refused
    renew_at, lapses_text, lapses_at = state.times()
    job.state, job.attempt = "running", job.attempt + 1
    job.claim_id, job.grant, job.lapses_at = str(uuid.uuid4()), secrets.token_urlsafe(32), lapses_at
    answer: dict[str, Any] = {
        "claimId": job.claim_id,
        "attempt": job.attempt,
        "renewAt": renew_at,
        "lapsesAt": lapses_text,
        "grant": job.grant,
        "kind": job.kind,
        "input": job.input,
        "traceparent": f"00-{job.trace_id}-{secrets.token_hex(8)}-01",
    }
    if job.model is not None:
        answer["model"] = dict(job.model)
    return 201, answer


def _granted(state: StandIn, job_id: str, claim_id: str, grant: str | None) -> StandInJob | None:
    job = state.jobs.get(job_id)
    if job is None or job.state != "running" or job.claim_id != claim_id or job.grant != grant:
        return None
    if job.lapses_at is None or job.lapses_at <= datetime.now(UTC):
        return None
    return job


def _output(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    if state.output_status is not None:
        return problem(state.output_status, "job.output_too_large")
    file_id = str(uuid.uuid4())
    state.outputs[file_id] = body
    job.output_ids.add(file_id)
    digest = hashlib.sha256(body).hexdigest()
    return 201, {"fileId": file_id, "size": len(body), "sha256": "0" * 64 if state.wrong_sha256 else digest}


def _input(state: StandIn, route: re.Match[str], headers: dict[str, str]) -> tuple[int, Any]:
    with state.lock:
        job = _granted(state, route[1], route[2], headers.get("x-job-grant"))
        if job is None:
            return problem(403, "job.grant_refused")
        if route[3] not in job.inputs:
            return problem(404, "request.not_found")
        return 200, Raw(job.inputs[route[3]])


def _jobs(state: StandIn, path: str, headers: dict[str, str], body: bytes) -> tuple[int, Any]:
    claims = CLAIMS.fullmatch(path)
    if claims:
        return _claim(state, claims[1], body)
    route = CLAIM_ROUTE.fullmatch(path)
    if route is None:
        return problem(404, "request.not_found")
    job_id, claim_id, action = route[1], route[2], route[3]
    forced = {"renewals": state.renew_status, "outcome": state.outcome_status}.get(action)
    if forced is not None:
        return problem(forced, "server.unavailable" if forced >= 500 else "job.grant_refused")
    job = _granted(state, job_id, claim_id, headers.get("x-job-grant"))
    if job is None:
        return problem(403, "job.grant_refused")
    reads = {"terms": _terms, "passages/sections": _sections, "passages/chapters": _chapters}
    if action in reads:
        return reads[action](state, job, body)
    answers = {"outputs": _output, "passages": _passages, "records": _records, "outcome": _outcome, "events": _events}
    return _renewal(state, job) if action == "renewals" else answers[action](state, job, body)


def _terms(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    """`POST …/terms` (Story 4.6): no body; an answer job's (from Story 5.3 part A a draft job's too) resolved terms,
    any other kind refused."""
    if state.terms is None:
        return problem(404, "request.not_found")
    if body:
        return problem(400, "request.invalid")
    if job.kind not in ("question.answer", "content.draft"):
        return problem(403, "job.terms_refused")
    if state.terms_status is not None:
        return problem(state.terms_status, "server.unavailable" if state.terms_status >= 500 else "job.grant_refused")
    return 200, state.terms


def _tier_of(job: StandInJob, source: str) -> str | None:
    tiers = job.input.get("tiers")
    for tier in tiers if isinstance(tiers, list) else []:
        if isinstance(tier, dict) and source in (tier.get("sources") or []):
            return str(tier.get("tier"))
    return None


def _sections(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    """`POST …/passages/sections` (contract 1.39.0): each id's section, its passages served as `_passages` serves them,
    with its refusals."""
    if state.sections is None:
        return problem(404, "request.not_found")
    if state.sections_status is not None:
        return problem(state.sections_status, "job.passages_refused")
    status, asked = _passages(state, job, body)
    if status != 200:
        return status, asked
    found = []
    for item in asked["passages"]:
        ids = next((section for section in state.sections if item["id"] in section), [item["id"]])
        _, section = _passages(state, job, json.dumps({"ids": ids}).encode())
        found.append({"id": item["id"], "passages": section["passages"]})
    return 200, {"sections": found}


def _chapters(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    """`POST …/passages/chapters` (contract 1.42.0): each id's chapter (1 to 4 ids), its passages served as `_passages`
    serves them, with its refusals."""
    if state.chapters is None:
        return problem(404, "request.not_found")
    if state.chapters_status is not None:
        return problem(state.chapters_status, "job.passages_refused")
    ids = json.loads(body).get("ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 4:
        return problem(400, "job.passages_invalid")
    status, asked = _passages(state, job, body)
    if status != 200:
        return status, asked
    found = []
    for item in asked["passages"]:
        chapter = next((one for one in state.chapters if item["id"] in one), [item["id"]])
        _, read = _passages(state, job, json.dumps({"ids": chapter}).encode())
        found.append({"id": item["id"], "passages": read["passages"]})
    return 200, {"chapters": found}


def _passages(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    ids = json.loads(body).get("ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or any(not isinstance(item, str) for item in ids):
        return problem(400, "job.passages_invalid")
    if state.passages_status is not None:
        return problem(state.passages_status, state.passages_code)
    wanted = list(dict.fromkeys(ids))
    found = []
    for passage_id in wanted:
        passage = state.passages.get(passage_id)
        tier = _tier_of(job, passage.source) if passage is not None else None
        if passage is None or tier is None:
            return problem(403, "scope.passage_refused")
        found.append(
            {
                "id": passage_id,
                "tier": tier,
                "text": passage.text,
                "sectionPath": passage.section_path,
                "page": passage.page,
            }
        )
    return 200, {"passages": found}


def _records(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    ids = json.loads(body).get("ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or any(not isinstance(item, str) for item in ids):
        return problem(400, "job.records_invalid")
    if state.records_status is not None:
        return problem(state.records_status, state.records_code)
    found = []
    for record_id in dict.fromkeys(ids):
        record = state.records.get(record_id)
        tier = _tier_of(job, record.source) if record is not None else None
        if record is None or tier is None:
            return problem(403, "scope.passage_refused")
        served: dict[str, Any] = {
            "id": record_id,
            "tier": tier,
            "type": record.type,
            "name": record.name,
            "fields": [{"name": name, "value": value} for name, value in record.fields],
            "page": record.page,
            "sectionPath": record.section_path,
        }
        if record.overrides is not None:
            served["overrides"] = record.overrides
        if record.overridden_by is not None:
            served["overriddenBy"] = record.overridden_by
        found.append(served)
    return 200, {"records": found}


EVENT_TYPES = ("delta", "citation", "tier")
TIER_WORDS = ("campaign", "system", "other", "model")
# Contract 1.38.0: the tier word of the GM's own content, taken only from a job whose input carries `ownContent`.
OWN_TIER_WORD = "own"


# Contract 1.40.0: the word of a text that holds rolled dice, taken only from a job whose input carries `rolls`.
ROLL_TIER_WORD = "roll"


def _events_valid(body: dict[str, Any], own_content: bool = False, rolls: bool = False) -> bool:
    events, usage = body.get("events"), body.get("usage") or []
    if type(body.get("batch")) is not int or body["batch"] < 1 or not isinstance(events, list) or len(events) > 500:
        return False
    for event in events:
        if not isinstance(event, dict) or event.get("type") not in EVENT_TYPES:
            return False
        if event["type"] == "delta" and not (isinstance(event.get("text"), str) and event["text"]):
            return False
        if event["type"] == "citation" and not (
            type(event.get("offset")) is int
            and event["offset"] >= 0
            and (isinstance(event.get("passageId"), str)) != (isinstance(event.get("recordId"), str))
        ):
            return False
        if event["type"] == "tier" and not (
            (
                event.get("tier") in TIER_WORDS
                or (own_content and event.get("tier") == OWN_TIER_WORD)
                or (rolls and event.get("tier") == ROLL_TIER_WORD)
            )
            and type(event.get("offset")) is int
            and event["offset"] >= 0
            and set(event) == {"type", "tier", "offset"}
        ):
            return False
    keys = ("input", "cacheRead", "cacheWrite", "output", "reasoning")
    return isinstance(usage, list) and all(
        isinstance(item, dict)
        and isinstance(item.get("callId"), str)
        and all(type(item.get(k)) is int for k in keys)
        and type(item.get("estimated", False)) is bool
        for item in usage
    )


def _events(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    if state.events_status is not None and (state.events_failures is None or state.events_failures > 0):
        if state.events_failures is not None:
            state.events_failures -= 1
        return problem(state.events_status, "server.unavailable" if state.events_status >= 500 else "job.refused")
    request = json.loads(body)
    if not _events_valid(request, job.input.get("ownContent") is True, job.input.get("rolls") is True):
        return problem(400, "job.events_invalid")
    stored = state.batches.setdefault(job.job_id, [])
    if state.stop_after is not None and len(stored) >= state.stop_after:
        for item in request.get("usage") or []:
            state.usage.setdefault(item["callId"], item)
        return 200, {"stop": True}
    last = max((item["batch"] for item in stored if item["claimId"] == job.claim_id), default=0)
    if request["batch"] > last + 1:
        return problem(409, "job.batch_out_of_order")
    if request["batch"] == last + 1:
        stored.append({"claimId": job.claim_id, **request})
        for item in request.get("usage") or []:
            state.usage.setdefault(item["callId"], item)
    return 200, {"stop": False}


def _renewal(state: StandIn, job: StandInJob) -> tuple[int, Any]:
    renew_at, lapses_text, lapses_at = state.times()
    job.lapses_at, job.renewals = lapses_at, job.renewals + 1
    return 200, {"renewAt": renew_at, "lapsesAt": lapses_text}


def _page(value: object, total: int) -> bool:
    return type(value) is int and 1 <= value <= total


STAGE = re.compile(r"[a-z][a-z0-9_]{0,31}")
LAYERS = ("text", "image")
OUTCOMES = ("read_directly", "read_by_ocr", "unreadable")


def _ranges(items: object, total: int, field_name: str | None, values: tuple[str, ...]) -> list[tuple[int, int]] | None:
    """The ranges of a report's array, or None when one is not `{firstPage, lastPage[, field]}` within the total."""
    if items is None:
        return []
    if not isinstance(items, list):
        return None
    found = []
    for item in items:
        if (
            not isinstance(item, dict)
            or not _page(item.get("firstPage"), total)
            or not _page(item.get("lastPage"), total)
        ):
            return None
        if item["lastPage"] < item["firstPage"] or (field_name is not None and item.get(field_name) not in values):
            return None
        found.append((item["firstPage"], item["lastPage"]))
    return found


def _no_repeats(found: list[tuple[int, int]]) -> bool:
    ordered = sorted(found)
    return all(later[0] > earlier[1] for earlier, later in itertools.pairwise(ordered))


def _next_valid(job: StandInJob, following: object, total: int, *, carries: bool = False) -> bool:
    if following is None:
        return True
    if not isinstance(following, list):
        return False
    known = job.output_ids | {job.input.get("inputFileId")}
    return all(_next_item_valid(item, known, total, carries=carries) for item in following)


def _next_item_valid(item: object, known: set[Any], total: int, *, carries: bool) -> bool:
    if not isinstance(item, dict) or not isinstance(item.get("stage"), str) or not STAGE.fullmatch(item["stage"]):
        return False
    first, last = item.get("firstPage"), item.get("lastPage")
    texts = item.get("input") == "texts"
    # Story 4.2: a records step reads the passages of its pages, which only a report carrying them may ask.
    over_passages = item.get("input") == "passages"
    if over_passages != (item["stage"] == "records") or (over_passages and (first is None or not carries)):
        return False
    if (first is None) != (last is None) or (not texts and not over_passages and item.get("input") not in known):
        return False
    return first is None or (_page(first, total) and _page(last, total) and first <= last)


def _report_total(job: StandInJob, result: dict[str, Any]) -> int | None:
    """The report's page total, or the chain's from the claim input (the same when both are given); 0 when neither is
    known; None when the report's is not a page total or differs from the chain's."""
    version = result.get("pipelineVersion")
    if not isinstance(version, str) or not PIPELINE_VERSION.fullmatch(version):
        return None
    reported, chain = result.get("pageTotal"), job.input.get("pageTotal")
    if reported is not None and (not _page(reported, 1_000_000) or (chain is not None and reported != chain)):
        return None
    return int(reported) if reported is not None else int(chain) if type(chain) is int else 0


def _files_valid(job: StandInJob, result: dict[str, Any]) -> bool:
    original = result.get("original")
    if original is not None and (not isinstance(original, dict) or original.get("fileId") not in job.output_ids):
        return False
    files = [item for name in ("batches", "texts") for item in (result.get(name) or [])]
    views = result.get("pageViews") or []
    pictures = [view["picture"] for view in views if isinstance(view, dict) and view.get("picture") is not None]
    named = [item.get("fileId") for item in [*files, *pictures] if isinstance(item, dict)]
    return (
        all(isinstance(item, dict) for item in [*files, *pictures])
        and all(file_id in job.output_ids for file_id in named)
        and len(named) == len(set(named))
    )


def _pages_valid(result: dict[str, Any], total: int) -> bool:
    batches = _ranges(result.get("batches"), total, None, ())
    layers = _ranges(result.get("layers"), total, "layer", LAYERS)
    pages = _ranges(result.get("pages"), total, "outcome", OUTCOMES)
    texts = _ranges(result.get("texts"), total, None, ())
    if batches is None or layers is None or pages is None or texts is None:
        return False
    read = {
        page
        for item in result.get("pages") or []
        if item["outcome"] != "unreadable"
        for page in range(item["firstPage"], item["lastPage"] + 1)
    }
    covered = all(page in read for first, last in texts for page in range(first, last + 1))
    return covered and _no_repeats(layers) and _no_repeats(pages)


MAX_PASSAGE = 16_384
MAX_DEPTH = 32
MAX_TITLE = 1000


def _title(value: object) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= MAX_TITLE


def _place_valid(item: dict[str, Any]) -> bool:
    """Boxes (each four fractions) or a range (`[start, end)`, not empty), never both nor neither."""
    boxes, span = item.get("boxes"), item.get("range")
    if (boxes is None) == (span is None):
        return False
    if boxes is not None:
        return isinstance(boxes, list) and all(
            isinstance(box, list)
            and len(box) == 4
            and all(type(side) in (int, float) and 0 <= side <= 1 for side in box)
            for box in boxes
        )
    return (
        isinstance(span, list) and len(span) == 2 and all(type(end) is int for end in span) and 0 <= span[0] < span[1]
    )


def _passages_valid(result: dict[str, Any], total: int) -> bool:
    """Passages (page, text of 1 to 16,384 code points, a path of at most 32 titles, a place) and outline entries
    (level, title of 1 to 1,000 code points, page), every page within the total."""
    passages, outline = result.get("passages"), result.get("outline")
    if passages is None and outline is None:
        return True
    passages, outline = passages or [], outline or []
    if not isinstance(passages, list) or not isinstance(outline, list):
        return False
    for item in passages:
        if (
            not isinstance(item, dict)
            or not _page(item.get("page"), total)
            or not isinstance(item.get("text"), str)
            or not 1 <= len(item["text"]) <= MAX_PASSAGE
            or not isinstance(item.get("sectionPath"), list)
            or len(item["sectionPath"]) > MAX_DEPTH
            or not all(_title(name) for name in item["sectionPath"])
            or not _place_valid(item)
        ):
            return False
    return all(
        isinstance(entry, dict)
        and type(entry.get("level")) is int
        and 0 <= entry["level"] <= 1000
        and _title(entry.get("title"))
        and _page(entry.get("page"), total)
        for entry in outline
    )


MAX_SIDE = 10_000
MAX_LINES = 10_000
MAX_LINE = 4_096
MAX_PAGE_TEXT = 16_384


def _box(box: object) -> bool:
    return (
        isinstance(box, list) and len(box) == 4 and all(type(side) in (int, float) and 0 <= side <= 1 for side in box)
    )


def _view_valid(view: object, read: set[int], seen: set[int]) -> bool:
    """A page view on a page this report gives an outcome, once: a picture (1 to 10,000 pixels a side) with at most
    10,000 lines of 1 to 4,096 code points and a box of four fractions, or a text page's text of at most 16,384."""
    if not isinstance(view, dict) or type(view.get("page")) is not int or view["page"] not in read:
        return False
    if view["page"] in seen or (view.get("picture") is None) == (view.get("text") is None):
        return False
    seen.add(view["page"])
    if view.get("text") is not None:
        return isinstance(view["text"], str) and len(view["text"]) <= MAX_PAGE_TEXT and view.get("lines") is None
    picture, lines = view["picture"], view.get("lines")
    sides = [picture.get("width"), picture.get("height")] if isinstance(picture, dict) else [None]
    return (
        all(type(side) is int and 1 <= side <= MAX_SIDE for side in sides)
        and isinstance(lines, list)
        and len(lines) <= MAX_LINES
        and all(
            isinstance(line, dict)
            and isinstance(line.get("text"), str)
            and 1 <= len(line["text"]) <= MAX_LINE
            and _box(line.get("box"))
            for line in lines
        )
    )


def _page_views_valid(result: dict[str, Any]) -> bool:
    """The report's page views (Story 1.19), each on a page of this report's `pages`."""
    views = result.get("pageViews")
    if views is None:
        return True
    if not isinstance(views, list):
        return False
    read = {page for item in result.get("pages") or [] for page in range(item["firstPage"], item["lastPage"] + 1)}
    seen: set[int] = set()
    return all(_view_valid(view, read, seen) for view in views)


MAX_RECORDS = 1_000
MAX_RECORD_NAME = 200
MAX_FIELDS = 64
MAX_FIELD_NAME = 200
MAX_FIELD_VALUE = 8_000
MAX_RECORD_PASSAGES = 100


def _filled(value: object, limit: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def _given_passages(job: StandInJob) -> set[str]:
    """The ids of the passages a records step's `passages` input served."""
    lines = job.inputs.get("passages", b"").decode("utf-8").splitlines()
    return {json.loads(line)["id"] for line in lines if line.strip()}


def _record_valid(item: object, types: list[str], given: set[str]) -> bool:
    if not isinstance(item, dict) or item.get("type") not in types or not _filled(item.get("name"), MAX_RECORD_NAME):
        return False
    fields, ids = item.get("fields"), item.get("passageIds")
    if not isinstance(fields, list) or len(fields) > MAX_FIELDS or not isinstance(ids, list):
        return False
    if not all(
        isinstance(pair, dict)
        and _filled(pair.get("name"), MAX_FIELD_NAME)
        and _filled(pair.get("value"), MAX_FIELD_VALUE)
        for pair in fields
    ):
        return False
    return 1 <= len(ids) <= MAX_RECORD_PASSAGES and len(set(ids)) == len(ids) and all(i in given for i in ids)


RECORDS_REPORT_KEYS = frozenset({"pipelineVersion", "pageTotal", "records", "proposals", "next"})
MAX_PROPOSALS = 20
MAX_PROPOSAL_NAME = 120
MAX_DEFINITION = 500
MAX_EXAMPLES = 3
MAX_QUOTE = 200


def _proposal_valid(item: object, given: set[str]) -> bool:
    """A records report's proposal (Story 4.4) as `IngestionSteps.Report.proposals` takes it: a kind, a name, a
    definition within its limit, and at most three examples, each a passage id and a quote (whether the quote is in its
    passage, the backend checks and drops; here a given passage is required too, as the worker only cites those)."""
    if not isinstance(item, dict) or item.get("kind") not in {"record_type", "term"}:
        return False
    name, definition, examples = item.get("name"), item.get("definition", ""), item.get("examples")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= MAX_PROPOSAL_NAME:
        return False
    if not isinstance(definition, str) or len(definition) > MAX_DEFINITION:
        return False
    if not isinstance(examples, list) or len(examples) > MAX_EXAMPLES:
        return False
    return all(
        isinstance(example, dict) and example.get("passageId") in given and _filled(example.get("quote"), MAX_QUOTE)
        for example in examples
    )


def _records_valid(job: StandInJob, result: dict[str, Any]) -> bool:
    """A records step's report carries its records (Story 4.2) and its proposals (Story 4.4) and nothing else (an empty
    `next` at most), and no other step's carries records or proposals."""
    found = result.get("records")
    if (job.input.get("input") == "passages") != (found is not None):
        return False
    if found is None and "proposals" in result:
        return False
    if found is None:
        return True
    if not set(result) <= RECORDS_REPORT_KEYS or result.get("next"):
        return False
    types = job.input.get("recordTypes") or []
    given = _given_passages(job)
    return (
        _proposals_valid(result.get("proposals", []), given)
        and isinstance(found, list)
        and len(found) <= MAX_RECORDS
        and all(_record_valid(i, types, given) for i in found)
    )


def _proposals_valid(proposals: object, given: set[str]) -> bool:
    """A records report's proposals (Story 4.4): at most `MAX_PROPOSALS`, each as `_proposal_valid` says."""
    return (
        isinstance(proposals, list)
        and len(proposals) <= MAX_PROPOSALS
        and all(_proposal_valid(item, given) for item in proposals)
    )


def ingestion_result_valid(job: StandInJob, result: object) -> bool:
    """The backend's rules for a done `ingestion` step (`IngestionSteps.Report.of` and its range checks): a pipeline
    version; the page total (the report's, or the chain's from the claim input, the same when both are given); an
    original, batches and texts that are outputs of this job; layers and outcomes within the total, no page twice;
    texts only over pages this report gives an outcome other than `unreadable`; next steps over a known file or every
    text file; passages and an outline within the backend's limits; page views on this report's pages, each picture
    an output of this job."""
    if not isinstance(result, dict):
        return False
    total = _report_total(job, result)
    return (
        total is not None
        and _files_valid(job, result)
        and _pages_valid(result, total)
        and _next_valid(job, result.get("next"), total, carries=result.get("passages") is not None)
        and _passages_valid(result, total)
        and _page_views_valid(result)
        and _records_valid(job, result)
    )


def draft_result_valid(result: object) -> bool:
    """The backend's rules for a done `content.draft` (Story 5.3 part B, `DraftJobs.completed`): no result or no
    proposal (a stopped draft, or part A's worker), or a result that is no object; else a proposal object whose name,
    trimmed, is a string of 1 to 120 code points, and whose `recordType` is a string or null (a key the system lacks
    is stored as null)."""
    if not isinstance(result, dict) or "proposal" not in result:
        # The backend reads a result that is no object (or has no proposal) as no proposal.
        return True
    proposal = result["proposal"]
    if not isinstance(proposal, dict):
        return False
    name, record_type = proposal.get("name"), proposal.get("recordType")
    return (
        isinstance(name, str)
        and 1 <= len(name.strip()) <= 120
        and (record_type is None or isinstance(record_type, str))
    )


def conflict_result_valid(state: StandIn, job: StandInJob, result: object) -> bool:
    """The backend's rules for a done `rule.check` (Story 7.5 part A, `RuleCheckJobs.completed`): `conflicts`, at most
    20 objects of a distinct `recordId` and a `disagreement` of 1 to 300 code points once trimmed, on one line; and
    every id a rule record the job's scope holds (a forged one refuses the whole result)."""
    conflicts = result.get("conflicts") if isinstance(result, dict) else None
    if not isinstance(conflicts, list) or len(conflicts) > 20:
        return False
    seen: set[str] = set()
    for conflict in conflicts:
        record_id = conflict.get("recordId") if isinstance(conflict, dict) else None
        sentence = conflict.get("disagreement") if isinstance(conflict, dict) else None
        if not isinstance(record_id, str) or record_id in seen or not isinstance(sentence, str):
            return False
        text = sentence.strip()
        if not 1 <= len(text) <= 300 or any(mark in text for mark in "\n\r\u0085\u2028\u2029"):
            return False
        record = state.records.get(record_id)
        if record is None or record.type != "rule" or _tier_of(job, record.source) is None:
            return False
        seen.add(record_id)
    return True


def _one_line(text: object, longest: int) -> bool:
    """A string of 1 to `longest` code points once trimmed, on one line (the backend's check of a one-line text)."""
    if not isinstance(text, str):
        return False
    trimmed = text.strip()
    return 1 <= len(trimmed) <= longest and not any(mark in trimmed for mark in "\n\r\u0085\u2028\u2029")


def balance_result_valid(state: StandIn, job: StandInJob, result: object) -> bool:
    """The backend's rules for a done `balance.check` (Story 7.6 part A, `BalanceCheckJobs.completed`): `level` null
    or one line of 1 to 120 code points; `comparableIds` at most 24 distinct ids, each a record of the job's
    `recordType` that the job's scope holds (a forged one refuses the whole result); `values` at most 12 objects of a
    one-line `name` (1 to 120), a `verdict` within, above or below, and a one-line `explanation` (1 to 300)."""
    if not isinstance(result, dict):
        return False
    level, ids, values = result.get("level"), result.get("comparableIds"), result.get("values")
    if "level" not in result or (level is not None and not _one_line(level, 120)):
        return False
    if not isinstance(ids, list) or len(ids) > 24 or len(set(map(str, ids))) != len(ids):
        return False
    for record_id in ids:
        record = state.records.get(record_id) if isinstance(record_id, str) else None
        if record is None or record.type != job.input.get("recordType") or _tier_of(job, record.source) is None:
            return False
    if not isinstance(values, list) or len(values) > 12:
        return False
    return all(
        isinstance(value, dict)
        and _one_line(value.get("name"), 120)
        and value.get("verdict") in ("within", "above", "below")
        and _one_line(value.get("explanation"), 300)
        for value in values
    )


def advice_result_valid(job: StandInJob, result: object) -> bool:
    """The backend's rules for a done `proposal.advice` (internal contract 1.35.0): `action` rename, merge or reject;
    `name` for a rename only, 1 to 120 code points once trimmed, on one line; `targetId` for a merge only, the id of
    one of the input's candidates; `reason` one line of 1 to 300 code points; no other key."""
    if not isinstance(result, dict) or not _one_line(result.get("reason"), 300):
        return False
    action = result.get("action")
    expected = {"rename": {"name"}, "merge": {"targetId"}, "reject": set()}.get(str(action))
    if expected is None or set(result) != {"action", "reason"} | expected:
        return False
    if action == "rename":
        return _one_line(result["name"], 120)
    if action == "merge":
        candidates = job.input.get("candidates") or []
        return result["targetId"] in [item.get("id") for item in candidates if isinstance(item, dict)]
    return True


def index_result_valid(result: object) -> bool:
    """The backend's rule for a done `index.change` (`IndexChanges.completed`): the recipe it was indexed with."""
    return (
        isinstance(result, dict)
        and isinstance(result.get("indexRecipe"), str)
        and bool(RECIPE.fullmatch(result["indexRecipe"]))
    )


def count_result_valid(job: StandInJob, result: object) -> bool:
    """The backend's rules for a done `index.count` (Story 10.6 part A, `IndexCount.counts`): `counts`, one object per
    listed source, each a source of the input once, with whole `passages` and `records` of at least 0."""
    counts = result.get("counts") if isinstance(result, dict) else None
    listed = {str(source).lower() for source in job.input.get("sources") or []}
    if not isinstance(counts, list) or not listed or len(counts) != len(listed):
        return False
    seen: set[str] = set()
    for entry in counts:
        if not isinstance(entry, dict):
            return False
        source = entry.get("source")
        if not isinstance(source, str) or source.lower() not in listed or source.lower() in seen:
            return False
        seen.add(source.lower())
        if not all(type(entry.get(key)) is int and entry[key] >= 0 for key in ("passages", "records")):
            return False
    return True


SUMMARY_KINDS = ("question.answer", "content.draft", "conversation.turn")
MAX_SUMMARY = 2400
# A claim's `summaryThrough` as the backend writes it: the conversation's summary epoch and a turn's id.
SUMMARY_THROUGH = re.compile(
    r"(0|[1-9][0-9]{0,18}):[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII
)


def summary_verdict(job: StandInJob, result: object) -> str | None:
    """What the backend does with a done outcome's `conversationSummary` (internal contract 1.37.0,
    `Conversations.summarized`): None for an absent or null one (nothing to do); `malformed` for one that is not an
    object, whose `text` is not a string, is blank or has more than 2,400 code points, or whose `through` is not a
    token; `stale` for a token that is not this claim's (the stand-in's conversation never changes meanwhile); else
    `stored`. None of these refuses the result: an ignored summary never fails the job."""
    reported = result.get("conversationSummary") if isinstance(result, dict) else None
    if reported is None:
        return None
    if not isinstance(reported, dict):
        return "malformed"
    text, through = reported.get("text"), reported.get("through")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_SUMMARY:
        return "malformed"
    if not isinstance(through, str) or len(through) > 64 or not SUMMARY_THROUGH.fullmatch(through):
        return "malformed"
    return "stored" if through == job.input.get("summaryThrough") else "stale"


def _usage_valid(usage: object) -> bool:
    keys = ("input", "cacheRead", "cacheWrite", "output", "reasoning")
    return (
        isinstance(usage, list)
        and len(usage) <= 16
        and all(
            isinstance(item, dict)
            and isinstance(item.get("callId"), str)
            and all(type(item.get(k)) is int and item[k] >= 0 for k in keys)
            and type(item.get("estimated", False)) is bool
            for item in usage
        )
    )


def _outcome(state: StandIn, job: StandInJob, body: bytes) -> tuple[int, Any]:
    outcome = json.loads(body)
    done = outcome["outcome"] == "done"
    if not _usage_valid(outcome.get("usage") or []):
        return problem(400, "request.invalid")
    result = outcome.get("result")
    checks: dict[str, Callable[[], bool]] = {
        "ingestion": lambda: ingestion_result_valid(job, result),
        "index.change": lambda: index_result_valid(result),
        "index.count": lambda: count_result_valid(job, result),
        "content.draft": lambda: draft_result_valid(result),
        "rule.check": lambda: conflict_result_valid(state, job, result),
        "balance.check": lambda: balance_result_valid(state, job, result),
        "proposal.advice": lambda: advice_result_valid(job, result),
    }
    if done and job.kind in checks and not checks[job.kind]():
        return problem(400, "job.result_invalid")
    job.outcomes.append(outcome)
    verdict = summary_verdict(job, result) if done and job.kind in SUMMARY_KINDS else None
    if verdict is not None:
        job.summaries.append(verdict)
    for item in outcome.get("usage") or []:
        state.usage.setdefault(item["callId"], item)
    if outcome["outcome"] == "failed":
        delivered = any(batch["events"] for batch in state.batches.get(job.job_id, []))
        last = outcome.get("retry") is False or job.attempt >= state.max_attempts or delivered
        job.state = "failed" if last else "offered"
    else:
        job.state = "done"
    job.grant = None
    return 204, None


def _recipe(state: StandIn, body: bytes) -> tuple[int, Any]:
    if state.recipe_status is not None:
        return problem(state.recipe_status, "server.unavailable")
    try:
        statement = json.loads(body)
    except ValueError:
        return problem(400, "request.invalid")
    recipe = statement.get("indexRecipe") if isinstance(statement, dict) else None
    if not isinstance(recipe, str) or not RECIPE.fullmatch(recipe):
        return problem(400, "request.invalid")
    with state.lock:
        state.recipe_statements.append(recipe)
    return 204, None


def _route(state: StandIn, method: str, path: str, headers: dict[str, str], body: bytes) -> tuple[int, Any]:
    if state.credential is not None and headers.get("authorization") != f"Bearer {state.credential}":
        return problem(401, "service.unauthenticated")
    if method == "GET" and path == "/internal/v1/version":
        return state.status, state.body if state.body is not None else {"version": state.version}
    inputs = INPUT_ROUTE.fullmatch(path)
    if method == "GET" and inputs is not None:
        return _input(state, inputs, headers)
    if method == "PUT" and path == "/internal/v1/index-recipe":
        return _recipe(state, body)
    if method != "POST":
        return problem(404, "request.not_found")
    delay = state.terms_delay if path.endswith("/terms") else 0.0
    if path.endswith("/passages/sections"):
        delay = state.sections_delay
    if delay > 0:
        # Outside the lock, so the answer's other calls go on meanwhile. Ended early when the stand-in stops.
        state.released.wait(delay)
    with state.lock:
        return _jobs(state, path, headers, body)


def serving(state: StandIn, tls: ssl.SSLContext | None = None) -> Iterator[StandIn]:
    """Serves the stand-in on a free local port until the caller is done: over plain HTTP, or over TLS with the given
    server context (L9 part A: the worker's verified calls to an https backend)."""

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, method: str) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            text = "" if "outputs" in self.path else body.decode("utf-8", "replace")
            state.requests.append({"method": method, "path": self.path, "body": text, **headers})
            status, answer = _route(state, method, self.path, headers, body)
            if answer is None:
                self.send_response(status)
                self.send_header("content-length", "0")
                self.end_headers()
            elif isinstance(answer, Raw):
                self._send(status, answer.content_type, answer.body)
            elif isinstance(answer, bytes):
                self._send(status, "application/json", answer)
            else:
                kind = "application/problem+json" if status >= 400 else "application/json"
                self._send(status, kind, json.dumps(answer).encode())

        def do_GET(self) -> None:
            self._answer("GET")

        def do_POST(self) -> None:
            self._answer("POST")

        def do_PUT(self) -> None:
            self._answer("PUT")

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    state.url = f"{'https' if tls is not None else 'http'}://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        state.released.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def stand_in() -> Iterator[StandIn]:
    yield from serving(StandIn())


@pytest.fixture(autouse=True)
def dumpable_again() -> Iterator[None]:
    yield
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0)


def log_lines(text: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]
