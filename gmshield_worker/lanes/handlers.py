"""The handlers by job kind. A handler runs one claimed attempt and says how it ended; the lane
claims, renews and reports. `cancel` is set when the work must stop (the claim was refused or
lapsed, or the worker is stopping): a handler checks it and returns early, and the lane then
reports nothing.

`ingestion` (Story 1.15, `gmshield_worker.ingestion.step`; its records steps call a model from Story 4.2),
`index.change` and `index.removal` (Story 2.1, `gmshield_worker.retrieval.indexing`; `index.record_removal` from Story
4.5 part B; `index.artifact` and `index.artifact_removal`, by the same two handlers, from Story 5.1 part B;
`index.owner_removal` from Story 8.7 part A; `index.count` from Story 10.6 part A),
`question.answer` (Story 2.4, `gmshield_worker.lanes.answer`), `content.draft` (Story 5.3 part A,
`gmshield_worker.lanes.draft`) and
`library.search` (Story 3.9, `gmshield_worker.lanes.search`), `rule.check` (Story 7.5 part A,
`gmshield_worker.lanes.conflict`), `balance.check` (Story 7.6 part A, `gmshield_worker.lanes.balance`) and
`proposal.advice` (internal contract 1.35.0, `gmshield_worker.lanes.advice`) run in every
mode; `probe`, `test.question` (Story 2.3,
`gmshield_worker.lanes.question`) and `test.model` (Story 2.10, `gmshield_worker.lanes.model_probe`) in test mode
only. The index and question handlers open a Qdrant client of
their own for each job. An answer, a draft and a turn search a question that has earlier turns with its standalone
query (`gmshield_worker.lanes.standalone`) unless `GMSHIELD_SEARCH_QUERY_REWRITE` is `false`, and fold the turns
that left the history window into the conversation's summary (`gmshield_worker.lanes.summary`) unless
`GMSHIELD_CONVERSATION_SUMMARY` is `false`.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from functools import partial
from typing import Protocol

from gmshield_worker.backend.client import ClaimedJob, JobsApi, Outcome, backend_httpx_args
from gmshield_worker.backend.files import JobFiles
from gmshield_worker.ingestion import step
from gmshield_worker.lanes import advice, answer, balance, conflict, draft, model_probe, probe, question, search, turn
from gmshield_worker.retrieval import indexing, store
from gmshield_worker.retrieval.embedding import Embedder
from gmshield_worker.settings import Settings


class Handler(Protocol):
    def __call__(self, job: ClaimedJob, cancel: threading.Event, /) -> Outcome: ...


def handlers_for(settings: Settings) -> Mapping[str, Handler]:
    """The handlers this worker runs: ingestion steps, the index, the answer, the draft, the turn the worker decides
    on, the library search, the rule check, the balance check and a proposal's advice always,
    the probe, the question probe and the model probe in test mode only."""
    backend_tls = backend_httpx_args(settings)
    files = JobFiles(settings.backend_url, settings.worker_credential, httpx_args=backend_tls)
    stores = partial(store.passage_store, settings.index)
    embedder = Embedder(settings.index.ollama_url)
    reader = JobsApi(settings.backend_url, settings.worker_credential, httpx_args=backend_tls)
    rewrite = settings.search_query_rewrite
    fold = settings.conversation_summary
    answers = answer.AnswerJob(reader, embedder, stores, settings.models, rewrite=rewrite, fold=fold)
    found: dict[str, Handler] = {
        step.KIND: step.IngestionStep(files, settings.work_dir, keys=settings.models),
        indexing.CHANGE: indexing.IndexChange(files, embedder, stores),
        indexing.REMOVAL: indexing.IndexRemoval(stores),
        indexing.RECORD_REMOVAL: indexing.IndexRecordRemoval(stores),
        indexing.ARTIFACT: indexing.IndexChange(files, embedder, stores),
        indexing.ARTIFACT_REMOVAL: indexing.IndexRemoval(stores),
        indexing.OWNER_REMOVAL: indexing.IndexOwnerRemoval(stores),
        indexing.COUNT: indexing.IndexCount(stores),
        answer.KIND: answers,
        draft.KIND: draft.DraftJob(reader, embedder, stores, settings.models, rewrite=rewrite, fold=fold),
        turn.KIND: turn.TurnJob(answers),
        search.KIND: search.SearchJob(reader, embedder, stores),
        conflict.KIND: conflict.ConflictJob(reader, embedder, stores, settings.models),
        balance.KIND: balance.BalanceJob(reader, embedder, stores, settings.models),
        advice.KIND: advice.AdviceJob(settings.models),
    }
    if settings.test_mode:
        found[probe.KIND] = probe.run
        found[question.KIND] = question.QuestionProbe(reader, embedder, stores)
        found[model_probe.KIND] = model_probe.ModelProbe(reader, settings.models)
    return found
