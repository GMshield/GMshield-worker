"""The oldest backend internal contract (`info.version` of `contracts/internal.json`) this worker
works with. Against an older backend the worker stays up, unhealthy, and keeps checking.

When the worker starts using something a newer contract added, raise the constant in the same
change as the refreshed `contracts/internal.json`, unless the worker gates that use on the backend's
version (as `INDEX_RECIPE_CONTRACT_VERSION` does) and works without it against an older backend.
"""

from __future__ import annotations

import re

# 1.13.0 (Story 3.5): a question input lists the `other` tier, and a passage's tier may be `other`.
# 1.14.0 (Story 3.7): an answer's events may carry a `tier` mark.
# 1.15.0 (Story 3.8): a question input carries `modelKnowledge`, and a `tier` mark may be `model`.
# 1.16.0 (Story 3.10): a question input carries `history`, the conversation's earlier turns.
# 1.17.0 (Story 4.2): an ingestion records step (the input `passages`, `recordTypes`, a report's `records`) and the
# usage an outcome carries.
# 1.18.0 (Story 4.3 part B): a library search's input may carry `recordType`, and its result's ids may name records.
# 1.19.0 (Story 4.3 part C): an answer reads records by id (`POST …/records`) and a citation may name a `recordId`.
# 1.20.0 (Story 4.4 part A): a records step's report may carry `proposals`.
# 1.21.0 (Story 4.4 part B): a record type is any key of `[a-z][a-z0-9_]{0,31}`, a records step's input carries
# `recordTypeNames` and a question's or a search's input `recordTypes`. The worker reads all three as optional, so the
# minimum stays at 1.20.0 (deploy order: worker, then frontend, then backend).
# 1.22.0 (Story 4.5 part B): an `index.record_removal` job deletes a deleted record's points by id. Only a backend at
# 1.22.0 creates one, so the minimum stays at 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.23.0 (Story 4.6): an answer resolves its question's terms (`POST …/terms`). A backend before 1.23.0 answers 404,
# and the search then runs as before, so the minimum stays at 1.20.0 (deploy order: backend, then worker).
# 1.24.0 (Story 5.1 part B): an `index.artifact` job indexes a GM's artifact as a records run of one record (kind
# `artifact`), and an `index.artifact_removal` job deletes its points. Only a backend at 1.24.0 creates either, so the
# minimum stays at 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.25.0 (Story 5.3 part A): a `content.draft` job writes a draft the GM asked for, with the same input and reads as a
# `question.answer` job. Only a backend at 1.25.0 creates one, and the worker reads nothing new, so the minimum stays at
# 1.20.0 (deploy order: backend, then worker, then frontend).
# 1.26.0 (Story 5.3 part B): a `content.draft` input may carry `recordTypeNames`, and a draft's result carries its
# `proposal` {name, recordType}. The worker reads the names as optional (each key is its own name without them), and a
# backend before 1.26.0 ignores a draft's result, so the minimum stays at 1.20.0 (deploy order: backend, then worker).
# 1.27.0 (Story 5.5 part A): a records read may carry `overrides` (on an artifact) and `overriddenBy` (on a system
# record). The worker reads both as optional (an older backend sends neither, and answers are as before), so the minimum
# stays at 1.20.0 (deploy order: backend, then worker, then frontend).
# 1.28.0 (Story 7.1): a `question.answer` or `content.draft` input may carry `party` ({size?, level?}), the turn's
# frozen party size and level, which the worker puts in the user turn as data. A backend before 1.28.0 sends none, and
# the prompt is as before, so the minimum stays at 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.29.0 (Story 7.5 part A): a `rule.check` job checks a GM's rule against the rule records of its campaign's scope: its
# input carries `rule` ({name, content}) in place of the question, it reads records by id, and its result carries
# `conflicts` ([{recordId, disagreement}]). Only a backend at 1.29.0 creates one, so the minimum stays at 1.20.0 (deploy
# order: backend, then worker, then frontend).
# 1.30.0 (Story 7.6 part A): a `balance.check` job checks a GM's content against the records of its own type and of the
# same level in its campaign's scope: its input carries `content` ({name, content}) and `recordType` in place of the
# question, it reads records by id, and its result carries `level`, `comparableIds` and `values` ([{name, verdict,
# explanation}]). Only a backend at 1.30.0 creates one, so the minimum stays at 1.20.0 (deploy order: backend, then
# worker, then frontend).
# 1.31.0 (Story 8.7 part A): an `index.owner_removal` job ({owner}) deletes every point of a deleted account. Only a
# backend at 1.31.0 creates one, so the minimum stays at 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.32.0 (Story 10.4): an entry of a question's, a search's or a check's `tiers` may carry its own `owner` and
# `tokenKey` (the sample library's reserved owner): that tier is searched as that owner, with the keyword vector of that
# key. A backend before 1.32.0 sends neither and every tier is the input's owner's, as before, so the minimum stays at
# 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.33.0 (Story 10.6 part A): an `index.count` job ({owner, sources}) counts each listed source's points by owner and
# source, and its result carries `counts` ([{source, passages, records}]): the points with no `record_type` and the
# record or artifact points. Only a backend at 1.33.0 creates one, so the minimum stays at 1.20.0 (deploy order:
# worker, then backend, then frontend).
# 1.34.0: a `conversation.turn` job has a draft's input and `area`; the worker decides whether it is a question or a
# draft and its result carries `kind`. Only a backend at 1.34.0 creates one, so the minimum stays at 1.20.0 (deploy
# order: worker, then backend, then frontend).
# 1.35.0: a `proposal.advice` job suggests how to settle an ontology proposal whose name is taken: its input carries
# `language`, `proposal` ({kind, name, definition, examples}), `taken` ({kind, name, definition} or null) and
# `candidates` ([{id, name, definition}]), it reads nothing through the backend, and its result carries `action`
# (rename, merge or reject), `reason` and, for a rename, `name`, for a merge, `targetId`. Only a backend at 1.35.0
# creates one, so the minimum stays at 1.20.0 (deploy order: worker, then backend, then frontend).
# 1.36.0: a `conversation.turn` job's `area` may be `rules` (a rule the GM dictates there is content to draft). A
# description only: the worker already knew the area, so the minimum stays at 1.20.0.
# 1.37.0: the input of `question.answer`, `content.draft` and `conversation.turn` carries the conversation's running
# summary beside `history` (`summary`, `unsummarized`, `summaryThrough`), and their result may carry
# `conversationSummary` ({text, through}): the summary and the unsummarized turns merged, reported with the claim's
# token. The worker reads the three keys as optional (a backend before 1.37.0 sends none: the prompts are as before and
# no summary is reported), and a backend before 1.37.0 is never sent one, so the minimum stays at 1.20.0 (deploy order:
# backend, then worker).
# 1.38.0: the input of `question.answer`, `content.draft` and `conversation.turn` carries `ownContent` (true: the
# backend takes a `tier` event of the word `own`, a part that holds the GM's own content, and a turn with one is not
# silent). The worker reads the key as optional and posts an `own` mark only for an input that carries it: a backend
# before 1.38.0 sends none and would refuse a batch with that word, so it is never sent one and turns are as before.
# The minimum stays at 1.20.0 (deploy order: backend, then worker, then frontend; any order is safe for the worker).
# 1.39.0: an answer and a draft read the whole sections of the passages they found (`POST …/passages/sections`). A
# backend before 1.39.0 answers 404, and they go on with the passages alone, so the minimum stays at 1.20.0 (deploy
# order: any).
# 1.40.0: the input of `question.answer`, `content.draft` and `conversation.turn` carries `rolls` (true: the backend
# takes a `tier` event of the word `roll`, which says that the text holds dice the worker rolled, and a turn with one is
# not silent). The worker reads the key as optional and posts the word only for an input that carries it, so the minimum
# stays at 1.20.0 (deploy order: any).
# 1.41.0: a line of an index run's passages carries `sectionPath`, the whole path, beside `title`, its last element.
# Index recipe "3" needs it, and a source indexed without it would record "3" all the same, so the minimum is 1.41.0
# (deploy order: backend, then worker; an older worker reads `title` alone).
MINIMUM_BACKEND_CONTRACT_VERSION = "1.41.0"
# The first contract with `PUT /internal/v1/index-recipe`: the worker states its index recipe at every check only to a
# backend at least this new, and works as before with an older one (the minimum above stays).
INDEX_RECIPE_CONTRACT_VERSION = "1.12.0"

_VERSION = re.compile(r"(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})", re.ASCII)

type Version = tuple[int, int, int]


def parse_version(value: object) -> Version | None:
    """`major.minor.patch`, or `None` for anything else (pre-releases included)."""
    if not isinstance(value, str):
        return None
    match = _VERSION.fullmatch(value)
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def meets_minimum(reported: object, minimum: str = MINIMUM_BACKEND_CONTRACT_VERSION) -> bool:
    """Whether a reported version is valid and at least the minimum."""
    floor = parse_version(minimum)
    if floor is None:
        raise ValueError("The minimum contract version is not major.minor.patch")
    version = parse_version(reported)
    return version is not None and version >= floor
