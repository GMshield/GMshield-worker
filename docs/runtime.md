# Start-up, lanes and shutdown

How the worker process starts, checks the backend, reports its health, logs, consumes jobs from its two Redis
streams and stops. The supervisor is `gmshield_worker/main.py` (`python -m gmshield_worker.main`); the lanes are in
`gmshield_worker/lanes/`. What each job kind does is in the other pages, linked from [Handlers](#handlers).

## Start-up order

0. **Non-dumpable.** `PR_SET_DUMPABLE 0`, before anything else; refused, the start
   stops with exit status 78 (`startup.refused`, reason `process.dumpable`).
1. **Tracing, then settings.** Any trace export stops the start, in every mode, with exit status 78
   (`startup.refused`, reason `tracing.on`, naming the variables; see
   [Tracing is refused](security.md#tracing-is-refused)). Then, outside
   test mode, a missing or invalid setting stops the start with exit status 78 and one
   `startup.refused` line that names the settings, never a value.
2. **Work folder.** Everything inside `GMSHIELD_WORK_DIR` is removed; the folder itself stays, and
   a symbolic link is removed as a link, never followed. A removal that fails is logged by error
   type and the start continues. A folder that is a link or a file, or that cannot be created or
   read, stops the start with exit status 78 (`startup.refused`, reason `workdir.unusable`).
3. **Backend.** `GET /internal/v1/version` is retried with exponential backoff (1 s doubling up to
   30 s, with jitter of plus or minus 20%, 2 s per attempt) until the backend answers. Each failure
   is logged by attempt and error type only.
4. **Lanes.** After the first compatible answer the supervisor starts the interactive lane, then
   the ingestion lane; SIGTERM stops both.
5. **Index recipe.** After every compatible answer of a backend at internal contract 1.12.0 or later
   (at the start, then every 30 s), the worker states its `INDEX_RECIPE` with
   `PUT /internal/v1/index-recipe` (`backend.client.state_index_recipe`, the worker's credential, no
   grant). The backend reacts as to a recipe stated at a claim: what was indexed under another
   recipe, or not at all, gets new index changes at once, so a deploy starts indexing within one
   check, before any question or job. The backend keeps the last recipe in memory only, so stating it
   at every check also covers a backend redeployed while the worker runs; the same recipe again
   changes nothing. A failed statement is logged (`index.recipe_unstated`, by error type, or
   `unexpected_answer` with the status) and changes neither the health nor the lanes; the next check
   states it again. The first success is logged once (`index.recipe_stated`). Against a backend
   before 1.12.0 the route is never called and the worker works as before
   (the gate is `INDEX_RECIPE_CONTRACT_VERSION`, apart from `MINIMUM_BACKEND_CONTRACT_VERSION`). Deploy order
   when this was introduced: the backend (internal contract 1.12.0, public 1.16.0), then the frontend, then this
   worker; the worker and the frontend do not depend on each other here. A rollback goes the other way.

## Contract version check

`MINIMUM_BACKEND_CONTRACT_VERSION` in `gmshield_worker/backend/contract.py`
is the oldest backend contract the worker accepts. After a compatible answer the worker logs
`worker.ready`, writes the health file and re-checks every 30 s. Against an older backend it logs
one `backend.incompatible` line with both versions, stays up, unhealthy, and keeps checking.

## Health

The file `/run/gmshield-worker/healthy` (a folder owned by the worker, mode 0700), refreshed on every compatible re-check and
removed as soon as a check fails. `python -m gmshield_worker.health` exits 0 when it exists and
is at most 90 s old. The worker opens no port, so health cannot be an HTTP endpoint.

## Backend calls

Only through the generated client, a new one per request: the worker's
credential (`Authorization: Bearer`), a W3C `traceparent` with the start-up trace id (a job's own
for its renewals and outcome) and a new span id, a 2 s timeout, no redirects, and no proxy taken
from the environment.

## Models at start

Every model call goes through `models/` ([Models and agents](models-and-agents.md)). The start calls no model,
Qdrant or Ollama; `startup.checked` logs `model` (`fake` in test mode, else `provider`) and the
`providers` the worker states at each claim.

## Logs

One JSON object per line, ERROR lines on standard error and the rest on standard
output: `timestamp`, `level`, `traceId`, `unit`, `event`, then ids,
numbers, versions, status codes, setting names or error types. Never content, never a secret,
never a URL.

## Lanes

Each lane reads only its own stream (`gmshield:work:interactive` or
`gmshield:work:ingestion`) with `XREADGROUP`, group `workers`, under one consumer name per process,
one message at a time and only while it has a free slot: the interactive lane has
`GMSHIELD_INTERACTIVE_CAPACITY` (default 2), the ingestion lane 1, so an interactive job is claimed
at once even while ingestion is busy. At start a lane takes over the messages pending for more than
2 minutes (`XAUTOCLAIM`): a worker that died between reading and claiming.
- For each message it claims the job (`POST /internal/v1/jobs/{id}/claims`). After a definite
  answer (2xx or 409) the message is acknowledged (`XACK`); after no answer or a 5xx it stays
  pending, and the backend offers the job again if nobody claims it. The backend alone decides
  retries.
- A claimed job runs its kind's handler while a timer renews the claim at its `renewAt`
  (`POST …/claims/{claimId}/renewals`, with `X-Job-Grant`). A refused renewal, or none answered
  before `lapsesAt`, stops the work and nothing is reported: the backend takes the job back. The
  outcome (`POST …/claims/{claimId}/outcome`: `done` with a result, or `failed` with a code) is
  retried while the claim lives. A handler that raises is a failed attempt (`worker.handler_failed`),
  a kind without a handler `worker.unknown_kind`.
- Every line about a job, and every renewal and outcome, carries the job's trace id (the claim's
  `traceparent`): the backend logs the same id for the same job.
- The handlers by kind are listed under [Handlers](#handlers).
- Redis down, restarted or not yet holding the group (`NOGROUP`): the lane logs
  `stream.unavailable` by error type and retries with backoff (1 s doubling up to 30 s). The worker
  never runs `XADD`, `XTRIM` or `XGROUP`; its Redis account allows only `AUTH`, `HELLO`, `PING`,
  `XREADGROUP`, `XACK`, `XAUTOCLAIM`, `XCLAIM` and `XPENDING` on the two streams. The client speaks
  RESP2 and sends no `CLIENT SETINFO`.

## Handlers

`lanes/handlers.py` maps each job kind to its handler. A handler runs one claimed attempt and says how it ended; the
lane claims, renews and reports.

| Kind | Mode | What it does | Details |
|---|---|---|---|
| `ingestion` | every | one step of a version's ingestion chain | [Ingestion](ingestion.md) |
| `index.change`, `index.artifact` | every | embeds and upserts a run of passages or records, or one artifact | [The index and retrieval](retrieval.md#indexing-an-accepted-material) |
| `index.removal`, `index.artifact_removal` | every | deletes every point of an owner's source | [The index and retrieval](retrieval.md#indexing-an-accepted-material) |
| `index.record_removal` | every | deletes the points of deleted records | [The index and retrieval](retrieval.md#removing-a-deleted-records-point) |
| `index.owner_removal` | every | deletes every point of a deleted account | [The index and retrieval](retrieval.md#removing-a-deleted-accounts-points) |
| `index.count` | every | counts each listed source's points, passages and records apart (`indexing.IndexCount`) | `gmshield_worker/retrieval/indexing.py` |
| `question.answer` | every | the cited answer to a question | [Conversation and creation jobs](conversation-jobs.md#the-answer-to-a-question-questionanswer) |
| `content.draft` | every | a draft written from the campaign's sources | [Conversation and creation jobs](conversation-jobs.md#drafts-contentdraft) |
| `conversation.turn` | every | decides between an answer and a draft, then runs it | [Conversation and creation jobs](conversation-jobs.md#a-turn-the-worker-decides-on-conversationturn) |
| `library.search` | every | a GM's search over the campaign's scope, no model | [The index and retrieval](retrieval.md#library-search) |
| `rule.check` | every | finds the rule records a rule disagrees with | [Conversation and creation jobs](conversation-jobs.md#checking-a-rule-against-the-rules-in-play-rulecheck) |
| `balance.check` | every | compares content with records of the same level | [Conversation and creation jobs](conversation-jobs.md#checking-contents-balance-balancecheck) |
| `proposal.advice` | every | suggests how to settle a proposal whose name is taken, no search | [Conversation and creation jobs](conversation-jobs.md#advice-on-a-proposal-whose-name-is-taken-proposaladvice) |
| `probe` | test only | works `workMs` and fails its first `failTimes` attempts with `probe.failed` | `gmshield_worker/lanes/probe.py` |
| `test.question` | test only | runs `find_passages` and reports the handed-over ids | [The index and retrieval](retrieval.md#finding-the-passages-that-answer-a-question) |
| `test.model` | test only | one model call through `AnswerWithTools` with `read_passages` | [Models and agents](models-and-agents.md#testmodel) |

## Shutdown

SIGTERM or SIGINT stops the lanes (a running job is abandoned unreported and the
backend takes it back when its claim lapses) and ends the process with exit status 0, whether it
is retrying or ready.
