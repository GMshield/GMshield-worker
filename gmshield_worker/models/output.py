"""One output shape for every provider (Story 2.10): text deltas, citations, usage and typed failures.

Each model call gets a worker-minted call id (a UUIDv7). `stream_call` streams one call of a LangChain chat model and
hands its events, in order, to `emit`:

- `TextDelta(text)`: display text, with the citation markers removed;
- `Citation(passage_id, offset)`: the model wrote `[[<passage id>]]` after a statement; the offset is where the marker
  stood, in code points of the display text. Only the ids that were given to the model (`CitationMarkers.give`) are
  kept: a marker with any other id is removed and cites nothing. Story 4.3 part C: a record id given to the model
  (`CitationMarkers.give(ids, records=True)`) is cited the same way, as `Citation(record_id, offset, record=True)`;
- `TierMark(tier, offset)` (Story 3.7): the model wrote `[[tier:<word>]]` to open one tier's version of the answer
  (the sources disagree); the offset is where the marker stood. Only a tier of a passage handed to the model
  (`CitationMarkers.give_tiers`, copied from the backend's label, never worked out here) is kept: any other word is
  removed and marks nothing. Story 3.8: `model` (`MODEL_TIER`) opens a part from the model's own knowledge, and is
  given only when the turn's model knowledge is on; otherwise a `[[tier:model]]` is removed like any other word.
  Internal contract 1.38.0: `own` (`OWN_TIER`) opens a part that holds the GM's own content (what the GM stated or
  dictated, written with no source). It is given only to an answer whose input says the backend takes it and carries
  earlier turns (`lanes.answer`); a draft is never given it and gets its mark from the worker's own check of the text
  it wrote (`lanes.draft.own_content_mark`). Anywhere else a `[[tier:own]]` is removed like any other word;
- `Usage(call_id, response_id, input, cache_read, cache_write, output, reasoning, estimated)`, once per call, from the
  model's `usage_metadata`. Input includes the cache reads and writes, output includes the reasoning, as LangChain
  counts them. A call stopped before the provider sent its usage reports an estimate instead (`estimated=True`, Story
  2.6): input is the code points of the messages' text ÷ 4, output the code points of the text emitted ÷ 4, both
  rounded up;
- `ModelFailed(code)`: `model.refused` (a refusal or a content filter), `model.question_flagged` (a prompt filter's
  jailbreak check flagged the user turn outside the documents: the question), `model.source_flagged` (its
  indirect-attack check flagged a document: a passage), `model.unavailable` (connection, timeout, 5xx, 429, an error
  inside the stream) or `model.truncated` (the length or max-tokens stop, or a prompt past the context window). The
  two prompt-filter codes come from Azure's 400 `content_filter` answer, `innererror.content_filter_result`; a filter
  block that flags neither is `model.refused`.

A roll: the model wrote `[[roll:<formula>]]` where a dice result belongs. Markers built with a `roll` (an answer's and a
draft's, `dice.rolled`) put its text there as display text; without one it is text like any other.

A sum: the model wrote `[[sum:<whole numbers joined by +, - or *>]]` where a number worked out from others belongs
(`summed`), and its result is put there as display text. A model asked to work out every number of a character sheet
left many of them "still to fill in" and got some wrong (QA of 2026-12-15): it now names the parts, and this code adds
them up, as it rolls the dice. An expression `summed` gives nothing for is left as its text.

The markers are parsed across chunks: a chunk that ends inside a possible marker holds that part back until the next
chunk decides it. A provider's own citation feature may be used inside `models/` only; outside, a citation is always
this event. Nothing inside a call is retried: a job retry is the only retry.

A stop reason arrives at the end of the stream, so text deltas may already have been emitted when a `content_filter`,
refusal or length stop turns into `ModelFailed`: a consumer must treat a trailing `ModelFailed` as ending the answer,
and the deltas already passed on are not withdrawn.

The GM's stop (Story 2.6): `stream_call` asks `should_stop` before it takes each chunk. Once it answers true, the
provider's stream is closed (no more chunks are read), the held-back marker text is flushed, the usage (or its estimate)
is emitted, and the call ends `stopped`, with no failure.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anthropic
import openai
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import Runnable

REFUSED = "model.refused"
QUESTION_FLAGGED = "model.question_flagged"
SOURCE_FLAGGED = "model.source_flagged"
UNAVAILABLE = "model.unavailable"
TRUNCATED = "model.truncated"
FAILURE_CODES: tuple[str, ...] = (REFUSED, QUESTION_FLAGGED, SOURCE_FLAGGED, UNAVAILABLE, TRUNCATED)

OPEN = "[["
CLOSE = "]]"
MAX_MARKER_ID = 64
_MARKER_ID = re.compile(r"[A-Za-z0-9-]{1,64}", re.ASCII)
# Story 3.7: `[[tier:<word>]]`, the word the tier as the backend writes it (any case).
TIER_PREFIX = "tier:"
# Story 3.8: the tier word of a part from the model's own knowledge, never a passage's tier.
MODEL_TIER = "model"
# Internal contract 1.38.0: the tier word of a part that holds the GM's own content, never a passage's tier and never
# the model's knowledge.
OWN_TIER = "own"
# Internal contract 1.40.0: the word that says the text holds dice the worker rolled. Never the model's to write.
ROLL_TIER = "roll"
_TIER_MARKER = re.compile(r"tier:([a-z]{1,16})", re.ASCII | re.IGNORECASE)
# The formula of a roll to make (`dice.rolled`), on one line.
_ROLL_MARKER = re.compile(r"roll:([^\[\]\n]{1,100})", re.IGNORECASE)
# A sum to work out (`summed`), on one line.
_SUM_MARKER = re.compile(r"sum:([^\[\]\n]{1,100})", re.IGNORECASE)
# What may still become a marker once more text arrives: the id (or the tier, roll or sum marker) so far, and perhaps
# the first closing bracket.
_PARTIAL_MARKER = re.compile(
    r"(?:[A-Za-z0-9-]{0,64}|tier:[a-z]{0,16}|(?:roll|sum):[^\[\]\n]{0,100})\]?", re.ASCII | re.IGNORECASE
)
# The minus signs a model writes besides the hyphen-minus: U+2212 and the en dash.
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-"})
# A sum: whole numbers of at most four digits joined by +, - or *, with brackets, an optional sign before the first
# number or bracket; white space anywhere. Only these characters, and a total of at most `_SUM_MOST` either way.
_SUM_TEXT = re.compile(r"[\d\s+*()-]+", re.ASCII)
_SUM_NUMBER = re.compile(r"\d+", re.ASCII)
_SUM_DIGITS = 4
_SUM_MOST = 1_000_000_000
# What parsing or working out a text that is no sum raises. A tuple of its own: Semgrep cannot parse the bare form that
# the formatter writes for several exceptions in one clause (PEP 758).
_NO_SUM = (SyntaxError, ValueError, RecursionError)
_SUM_OPERATORS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}

# The stop reasons of each provider's stream (Chat Completions `finish_reason`, Anthropic `stop_reason`).
_TRUNCATED_STOPS = frozenset({"length", "max_tokens", "model_context_window_exceeded"})
_REFUSED_STOPS = frozenset({"content_filter", "refusal"})
_CONTENT_FILTER = "content_filter"
# The prompt filter's categories with a code of their own, in the order they are checked (Azure's Prompt Shields).
_FLAGGED_CATEGORIES = (("jailbreak", QUESTION_FLAGGED), ("indirect_attack", SOURCE_FLAGGED))
# Anthropic's error events inside a stream that are the provider's own failure.
_UNAVAILABLE_ERRORS = frozenset({"overloaded_error", "api_error", "rate_limit_error", "timeout_error"})
_TOO_MANY_REQUESTS = 429
_SERVER_ERROR = 500
_FIRST_ERROR_STATUS = 400


@dataclass(frozen=True)
class TextDelta:
    """Display text, citation markers removed. Library-derived: never logged."""

    text: str


@dataclass(frozen=True)
class Citation:
    """A given passage id, cited at this code-point offset of the display text; from Story 4.3 part C a given record
    id (`record` true), cited the same way."""

    passage_id: str
    offset: int
    record: bool = False


@dataclass(frozen=True)
class TierMark:
    """A handed passage's tier (Story 3.7), `model` (Story 3.8) or `own` (contract 1.38.0): that tier's version of the
    answer, the model's own knowledge, or a part that holds the GM's own content starts at this code-point offset of
    the display text."""

    tier: str
    offset: int


@dataclass(frozen=True)
class Usage:
    """One call's tokens, reported once under the worker's call id, with the provider's response id when there is
    one."""

    call_id: str
    response_id: str | None
    input: int
    cache_read: int
    cache_write: int
    output: int
    reasoning: int
    estimated: bool = False


@dataclass(frozen=True)
class ModelFailed:
    """The call ended without a usable answer: `model.refused`, `model.question_flagged`, `model.source_flagged`,
    `model.unavailable` or `model.truncated`."""

    code: str


type StreamedEvent = TextDelta | Citation | TierMark
type ModelEvent = TextDelta | Citation | TierMark | Usage | ModelFailed
type Emit = Callable[[ModelEvent], None]


def _worked_out(node: ast.expr) -> int:
    """The value of a parsed sum, or `ValueError` for anything but whole numbers, `+`, `-` and `*`."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value: int = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _worked_out(node.operand)
        value = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp) and type(node.op) in _SUM_OPERATORS:
        value = _SUM_OPERATORS[type(node.op)](_worked_out(node.left), _worked_out(node.right))
    else:
        raise ValueError(node)
    if abs(value) > _SUM_MOST:
        raise ValueError(value)
    return value


def summed(text: str) -> str | None:
    """The result of a sum the model wrote (`[[sum:...]]`): whole numbers joined by `+`, `-` or `*`, with brackets, as
    arithmetic reads them: "8+3+2" is "13" and "10+2+4*(6+2)" is "44". A sign before its first number asks for the
    result's sign as well, as a bonus is written: "+3+2" is "+5", "+1-2" is "-1" and "-1+2" is "+1" (a bonus of -1
    and +2 was shown as "1", QA of 2026-12-15). None for a text that is no such sum, a number of more than four
    digits, or a total past a billion either way."""
    plain = text.translate(_MINUS).strip()
    numbers = _SUM_NUMBER.findall(plain)
    if not _SUM_TEXT.fullmatch(plain) or not numbers or any(len(one) > _SUM_DIGITS for one in numbers):
        return None
    try:
        total = _worked_out(ast.parse(plain, mode="eval").body)
    except _NO_SUM:
        return None
    return f"{total:+d}" if plain.startswith(("+", "-")) else str(total)


def new_call_id() -> str:
    """A worker-minted call id: a UUIDv7, so ids sort by time."""
    return str(uuid.uuid7())


class CitationMarkers:
    """Removes `[[<passage id>]]` and `[[tier:<word>]]` markers from streamed text and turns the given ids into
    citations and the given tiers into tier marks. With a `roll`, a `[[roll:<formula>]]` becomes the text it gives for
    that formula; `rolls` counts them. A formula it gives nothing for is left as its text, and is no roll. A
    `[[sum:<expression>]]` becomes its result (`summed`), or its text when it is no sum.

    The display offset runs across every call of one answer, so a graph that calls the model again after a tool keeps
    counting where the last call stopped.
    """

    def __init__(self, given: Iterable[str] = (), *, roll: Callable[[str], str | None] | None = None) -> None:
        self._roll = roll
        self.rolls = 0
        self._given: dict[str, str] = {}
        self._records: set[str] = set()
        self._tiers: set[str] = set()
        self._held = ""
        self._offset = 0
        self.give(given)

    @property
    def offset(self) -> int:
        """The length of the display text so far, in code points."""
        return self._offset

    def give(self, ids: Iterable[str], *, records: bool = False) -> None:
        """Ids handed to the model (tool results, user-turn data): only these may be cited. With `records` (Story 4.3
        part C) they are records' ids, and a citation of one says so."""
        for passage_id in ids:
            self._given.setdefault(passage_id.lower(), passage_id)
            if records:
                self._records.add(passage_id.lower())

    def give_named(self, names: Mapping[str, str], *, records: bool = False) -> None:
        """Sources handed to the model under a name of this answer's own (`lanes.short_ids`): a marker that holds the
        name cites the id it stands for. With `records` they are records, as in `give`."""
        for name, source in names.items():
            self._given.setdefault(name.lower(), source)
            if records:
                self._records.add(name.lower())

    def give_tiers(self, tiers: Iterable[str]) -> None:
        """The tiers of the passages handed to the model, as the backend labelled them, `MODEL_TIER` when the turn's
        model knowledge is on and `OWN_TIER` when the answer may say what the GM stated earlier: only these may be
        marked."""
        self._tiers.update(tier.lower() for tier in tiers)

    def feed(self, text: str) -> list[StreamedEvent]:
        """The events of one more piece of text; a possible marker at its end is held back."""
        buffer, self._held = self._held + text, ""
        events: list[StreamedEvent] = []
        plain: list[str] = []
        position = 0
        while position < len(buffer):
            start = buffer.find(OPEN, position)
            if start < 0:
                end = len(buffer) - 1 if buffer.endswith("[") else len(buffer)
                plain.append(buffer[position:end])
                self._held = buffer[end:]
                break
            plain.append(buffer[position:start])
            close = buffer.find(CLOSE, start + len(OPEN))
            inside = buffer[start + len(OPEN) : close] if close >= 0 else buffer[start + len(OPEN) :]
            if close < 0 and _PARTIAL_MARKER.fullmatch(inside):
                self._held = buffer[start:]
                break
            if close >= 0 and _MARKER_ID.fullmatch(inside):
                self._text(plain, events)
                cited = self._given.get(inside.lower())
                if cited is not None:
                    events.append(Citation(cited, self._offset, inside.lower() in self._records))
                position = close + len(CLOSE)
                continue
            tier = _TIER_MARKER.fullmatch(inside) if close >= 0 else None
            if tier is not None:
                self._text(plain, events)
                word = tier.group(1).lower()
                if word in self._tiers:
                    events.append(TierMark(word, self._offset))
                position = close + len(CLOSE)
                continue
            formula = _ROLL_MARKER.fullmatch(inside) if close >= 0 and self._roll is not None else None
            if formula is not None and self._roll is not None:
                result = self._roll(formula.group(1))
                plain.append(formula.group(1) if result is None else result)
                self.rolls += result is not None
                position = close + len(CLOSE)
                continue
            added = _SUM_MARKER.fullmatch(inside) if close >= 0 else None
            if added is not None:
                result = summed(added.group(1))
                plain.append(added.group(1) if result is None else result)
                position = close + len(CLOSE)
                continue
            # Not a marker: the first bracket is text, and the scan goes on from the second.
            plain.append("[")
            position = start + 1
        self._text(plain, events)
        return events

    def flush(self) -> list[StreamedEvent]:
        """What was held back at the end of the stream is text: a marker that never closed cites nothing."""
        held, self._held = self._held, ""
        events: list[StreamedEvent] = []
        self._text([held], events)
        return events

    def _text(self, plain: list[str], events: list[StreamedEvent]) -> None:
        text = "".join(plain)
        plain.clear()
        if text:
            events.append(TextDelta(text))
            self._offset += len(text)


def _count(details: Mapping[str, Any] | None, *names: str) -> int:
    if not details:
        return 0
    return sum(int(details.get(name) or 0) for name in names)


def usage_of(call_id: str, response_id: str | None, message: AIMessage | None) -> Usage | None:
    """The call's usage from LangChain's `usage_metadata`, or `None` when the provider sent none."""
    metadata = message.usage_metadata if message is not None else None
    if not metadata:
        return None
    inputs = metadata.get("input_token_details")
    outputs = metadata.get("output_token_details")
    return Usage(
        call_id=call_id,
        response_id=response_id,
        input=int(metadata.get("input_tokens") or 0),
        cache_read=_count(inputs, "cache_read"),
        cache_write=_count(inputs, "cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"),
        output=int(metadata.get("output_tokens") or 0),
        reasoning=_count(outputs, "reasoning"),
    )


def stop_failure(metadata: Mapping[str, Any]) -> str | None:
    """`model.truncated` or `model.refused` from a chunk's stop reason or refusal; `None` for a normal stop."""
    stop = metadata.get("finish_reason") or metadata.get("stop_reason")
    if stop in _TRUNCATED_STOPS:
        return TRUNCATED
    if stop in _REFUSED_STOPS or metadata.get("refusal"):
        return REFUSED
    return None


def _error_code(body: object) -> str | None:
    """The `code` or `type` of a provider's error body, at its top or under `error`."""
    if not isinstance(body, Mapping):
        return None
    inner = body.get("error")
    for found in (body, inner if isinstance(inner, Mapping) else {}):
        for name in ("code", "type"):
            value = found.get(name)
            if isinstance(value, str) and value != "error":
                return value
    return None


def failure_code(error: BaseException) -> str | None:
    """The typed failure of an exception from a model call, or `None` for one that is not the provider's to report
    (it propagates: the lane reports the attempt failed by the exception's type only). A prompt past the context
    window is `model.truncated`, whatever status it came with: another attempt would overflow again."""
    if isinstance(error, ContextOverflowError):
        return TRUNCATED
    if isinstance(error, openai.APIStatusError | anthropic.APIStatusError):
        return _status_failure(error.status_code, error.body)
    unreachable = (
        ModelRateLimitError,
        ModelAPIError,
        ModelConnectionError,
        ModelTimeoutError,
        openai.APIConnectionError,
        anthropic.APIConnectionError,
        # An error event inside a Chat Completions stream: the provider failed after it answered 200.
        openai.APIError,
    )
    return UNAVAILABLE if isinstance(error, unreachable) else None


def _filter_failure(body: object) -> str:
    """The code of a content-filter block, from `innererror.content_filter_result` (the OpenAI SDK's `body` is the
    error object itself; under `error` too). The categories that are `filtered` decide: jailbreak first
    (`model.question_flagged`), then indirect attack (`model.source_flagged`), any other `model.refused`. Only when none
    is filtered does a category that is only `detected` (annotated) name the cause, in the same order."""
    if not isinstance(body, Mapping):
        return REFUSED
    nested = body.get("error")
    for found in (body, nested if isinstance(nested, Mapping) else {}):
        inner = found.get("innererror")
        result = inner.get("content_filter_result") if isinstance(inner, Mapping) else None
        if not isinstance(result, Mapping):
            continue
        filtered = {name for name, verdict in result.items() if _verdict(verdict, "filtered")}
        named = filtered or {name for name, verdict in result.items() if _verdict(verdict, "detected")}
        for category, code in _FLAGGED_CATEGORIES:
            if category in named:
                return code
        return REFUSED
    return REFUSED


def _verdict(verdict: object, key: str) -> bool:
    return isinstance(verdict, Mapping) and verdict.get(key) is True


def _status_failure(status: int, body: object) -> str | None:
    """A provider's error answer: 429 and 5xx are outages, a content filter a refusal (or a flagged question or
    source), and an error event inside an Anthropic stream (status 200) an outage when it is the provider's own
    failure."""
    if status == _TOO_MANY_REQUESTS or status >= _SERVER_ERROR:
        return UNAVAILABLE
    code = _error_code(body)
    if code == _CONTENT_FILTER:
        return _filter_failure(body)
    if status < _FIRST_ERROR_STATUS and code in _UNAVAILABLE_ERRORS:
        return UNAVAILABLE
    return None


def response_id_of(metadata: Mapping[str, Any]) -> str | None:
    """The provider's response id in a message's metadata, or `None` (LangChain's own `lc_` run ids are not one)."""
    return _response_id(metadata)


def _response_id(metadata: Mapping[str, Any]) -> str | None:
    value = metadata.get("id")
    return value if isinstance(value, str) and value and not value.startswith("lc_") else None


@dataclass
class CallResult:
    """How one call ended: the whole message (for its tool calls) when it answered, else the failure's code, or
    `stopped` (no message, no failure) when `should_stop` ended it."""

    message: AIMessageChunk | None
    failed: str | None = None
    stopped: bool = False


CODE_POINTS_PER_TOKEN = 4


def estimated_usage(call_id: str, messages: Sequence[BaseMessage], emitted: int) -> Usage:
    """An estimate for a call the provider sent no usage for: the code points of the messages' text, and of the
    `emitted` display text, each ÷ 4 and rounded up."""
    sent = sum(len(message.text) for message in messages)
    return Usage(
        call_id=call_id,
        response_id=None,
        input=math.ceil(sent / CODE_POINTS_PER_TOKEN),
        cache_read=0,
        cache_write=0,
        output=math.ceil(emitted / CODE_POINTS_PER_TOKEN),
        reasoning=0,
        estimated=True,
    )


def _close(stream: object) -> None:
    """Closes a provider's stream that was left before its end, so its connection is let go."""
    close = getattr(stream, "close", None)
    if callable(close):
        close()


@dataclass
class _Streamed:
    """What one call's stream gave so far: kept when the stream fails or is stopped."""

    whole: AIMessageChunk | None = None
    response_id: str | None = None
    stop_reason: str | None = None
    stopped: bool = False
    emitted: int = 0


def _read(
    stream: Any,
    markers: CitationMarkers,
    send: Callable[[StreamedEvent], None],
    should_stop: Callable[[], bool] | None,
    into: _Streamed,
) -> None:
    """Takes the stream's chunks into `into`, asking `should_stop` before each one."""
    chunks = iter(stream)
    while should_stop is None or not should_stop():
        chunk = next(chunks, None)
        if chunk is None:
            return
        if not isinstance(chunk, AIMessageChunk):
            continue
        into.whole = chunk if into.whole is None else into.whole + chunk
        into.response_id = into.response_id or _response_id(chunk.response_metadata)
        into.stop_reason = stop_failure(chunk.response_metadata) or into.stop_reason
        text = chunk.text
        if text:
            for event in markers.feed(text):
                send(event)
    into.stopped = True


def stream_call(
    model: BaseChatModel | Runnable[Any, Any],
    messages: Sequence[BaseMessage],
    *,
    markers: CitationMarkers,
    emit: Emit,
    call_id: str | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> CallResult:
    """Streams one model call, emitting its events as they come, then its usage, then a failure if it ended in one.

    `should_stop` is asked before each chunk is taken: once true, the call ends stopped, as the module says. An
    exception that is not a typed failure propagates; nothing is retried.
    """
    call = call_id or new_call_id()
    streamed = _Streamed()
    failed: str | None = None

    def send(event: StreamedEvent) -> None:
        if isinstance(event, TextDelta):
            streamed.emitted += len(event.text)
        emit(event)

    stream: Any = None
    try:
        stream = model.stream(list(messages))
        _read(stream, markers, send, should_stop, streamed)
    except Exception as error:
        failed = failure_code(error)
        if failed is None:
            raise
    finally:
        if streamed.stopped:
            _close(stream)
    for event in markers.flush():
        send(event)
    usage = usage_of(call, streamed.response_id, streamed.whole)
    if usage is None and streamed.stopped:
        usage = estimated_usage(call, messages, streamed.emitted)
    if usage is not None:
        emit(usage)
    if streamed.stopped:
        return CallResult(message=None, stopped=True)
    failed = failed or streamed.stop_reason
    if failed is not None:
        emit(ModelFailed(failed))
        return CallResult(message=None, failed=failed)
    return CallResult(message=streamed.whole)
