# Models and agents

Every model call of the worker goes through `gmshield_worker/models/`, the only place a provider SDK is imported, and
every agent is a LangGraph graph compiled in `gmshield_worker/agents/`. The backend chooses the provider, model and
tier of each attempt (AD-18, backend contract 1.9.0); the worker never chooses one and never falls back to another.
This page covers the claim's model choice, the chat models, the uniform output events and failure codes, the
agents, the test-mode fake model and the recorded provider streams.

## The claim's model

Every claim states `providers`: those the worker holds a key for (test mode: `azure-openai`,
`anthropic` and `openai`). A claim of a kind that calls a model answers `model: {provider, model, tier}`
(`ClaimedJob.model`; `None` for every other kind). The backend refuses such a job to a worker that did not state
its provider: the job ends `failed` with `job.provider_unavailable`, no attempt used, and the claim is answered
409 `job.not_offered`. A claim that names a provider the worker has no key for fails the attempt with
`model.provider_key_missing`, one it does not know with `model.provider_unknown`, both with `retry: false`.

## Chat models

The chat models are built by `chat_model` in `models/chat.py`. Azure OpenAI and OpenAI: `ChatOpenAI` on Chat Completions,
chosen explicitly (`use_responses_api=False`), at an explicit base URL (Azure: `GMSHIELD_AZURE_OPENAI_BASE_URL`,
the resource's `https://<host>/openai/v1/`, with the deployment name as the model; OpenAI:
`https://api.openai.com/v1`), `store=False`, `stream_usage=True`, no provider-hosted tool, no `api-version`, never
`AzureChatOpenAI`. Anthropic: `ChatAnthropic` at `https://api.anthropic.com`. Every model has `max_retries=0` (a
job retry is the only retry), a 60 s timeout and at most 4,096 output tokens. Test mode builds the fake model of
the claim's provider. Provider SDK and LangChain provider imports appear only in `models/` (a test fails the build
otherwise).

## Uniform output

The uniform output is `stream_call` in `models/output.py`. Each call has a worker-minted call id (a UUIDv7). Its
events, in order: `TextDelta` (display text, the citation markers removed), `Citation(passage_id, offset)` (the
model writes `[[<passage id>]]` after a statement; the offset is in code points of the display text; only ids
given to the model are kept, a marker with another id is removed; a marker split across chunks is held back until
the next chunk decides it), one `Usage(call_id, response_id, input, cache_read, cache_write, output, reasoning)`
from `usage_metadata` (input includes the cache reads and writes; the provider's response id when it sent one),
and `ModelFailed(code)` when the call ended in `model.refused` (a refusal or content filter),
`model.question_flagged` or `model.source_flagged` (Azure's 400 `content_filter` whose
`innererror.content_filter_result` has `jailbreak`, or `indirect_attack`, filtered; any other filtered category is
`model.refused`, and only when none is filtered does a `detected` one name the cause), `model.unavailable`
(connection, timeout, 5xx, 429, an error inside the stream) or `model.truncated` (the length or max-tokens stop,
or a prompt past the context window). Deltas may already have gone out before a trailing `ModelFailed`: it ends
the answer, and they are not withdrawn.

Stopping: `stream_call(..., should_stop=)` asks `should_stop` before it
takes each chunk; once it is true, the provider's stream is closed, the held-back marker text is flushed as text,
the usage the provider sent is emitted, or else an estimate marked `estimated=True` (input: the code points of the
messages' text ÷ 4; output: the code points of the text emitted ÷ 4; both rounded up), and the call ends
`CallResult(stopped=True)` with no failure. `AnswerWithTools` passes its `should_stop` into every call.
Any other exception propagates (the attempt fails as `worker.handler_failed`).

## Agents

The agents are in `agents/`. Every agent is a LangGraph graph compiled by `graphs.compile_graph`: in memory for one
job, with no persistence, shared store or pause (a test fails the build otherwise), run with no callback handler of ours and
within 10 steps. `AnswerWithTools` calls the model, runs the tools it asks for and gives their results back, at
most 4 calls (then `model.truncated`). Tools are read-only internal-API calls under the job's grant:
`read_passages` reads passages by id (`JobsApi.passages`) and gives their ids to the citation markers. Library
text enters only as tool results or user-turn data, never in the system prompt.

## Fake model

The fake model (`models/fake.py`) is used in test mode. It is a LangChain chat model shaped as its provider's integration
(Chat Completions chunks for `azure-openai` and `openai`, Anthropic chunks for `anthropic`), deterministic,
streamed in small chunks so markers split, citing the passage ids it was given. Directives in the user turn:
`fake:refusal`, `fake:outage`, `fake:truncated` (one `ModelFailed` each) and `fake:tool` (it calls
`read_passages` with the user turn's ids, then cites the results). For the
[standalone search query](conversation-jobs.md#the-standalone-search-query) it answers that the question stands
alone, unless the question holds a `fake:search <query>` line (that query) or `fake:search-refusal` (a refusal of
that call alone). For [the conversation's summary](conversation-jobs.md#a-running-summary-of-the-older-turns) it
answers a fixed sentence that counts the turns it was given, and fails that call alone when a turn to fold holds
`fake:summary-refusal`, `fake:summary-truncated`, `fake:summary-outage` or `fake:summary-long`. For [a turn's decision](conversation-jobs.md#a-turn-the-worker-decides-on-conversationturn) it
answers `draft` for a request with a `fake:draft` line, one that opens with a word asking for content (create,
add, register, define and their pt-BR forms, after a polite opening or not), or one with no question mark in a
creation assistant; `question` otherwise. In a draft, a `fake:own <text>` line of the request is
[the GM's own content](conversation-jobs.md#the-gms-own-content): one uncited line before the cited fields,
written even when no source was found. In an answer with earlier turns, a `fake:said <text>` line of the question
is what the GM said earlier: one uncited paragraph opened by `[[tier:own]]`
([the own-content mark](conversation-jobs.md#the-own-content-mark)).

## `test.model`

The job kind `test.model` (`lanes/model_probe.py`) exists in test mode only. Input `{prompt}` (1 to 4,000 characters); a one-node
graph around `AnswerWithTools` with `read_passages`; the result is `{model, events, usage}`. A typed failure fails
the attempt with its code (`model.unavailable` retried by the backend, the others with `retry: false`); a claim
without a model or a prompt fails with `model.input_invalid`. Lines carry ids, the provider, model and tier,
call counts and token totals, never a prompt or a text.

## Recorded streams

The recorded streams are in `tests/fixtures/models/`, replayed over HTTP by `tests/model_fixtures.py` in
`tests/test_model_recordings.py`. Each real chat model gets its provider's bytes: an answer (display text, its
citation, the usage), a refusal (for Azure also a Chat Completions refusal delta), a 503 and a length stop (and
for Anthropic an error inside the stream), mapped
to the same codes as the fake's. The requests are checked too: the explicit path, no `api-version`,
`store: false`, usage streamed, no tool, one request. The prompt is synthetic, with an invented passage. The
Anthropic cases are hand-built from its documented format (no Anthropic key exists). Azure's `answer` and
`length` are recorded on roberto-server, inside the worker image, with the server's `worker.env`, so the key
never leaves the server; the tool drops every header, replaces the response ids and refuses a body that holds the
key or the host, and only the cleaned file is copied back. Its `refusal`, `refusal_delta` and `outage` stay
hand-built (a synthetic prompt causes none of them). Each case says `recorded` or `hand-built`.

```sh
# on roberto-server, in a folder holding a copy of tools/ and tests/ (~/gm2-10-record):
docker run --rm --env-file ~/gmshield-ci/secrets/worker.env --user "$(id -u):$(id -g)" \
    -v ~/gm2-10-record:/record -w /record <worker image> python tools/record_model_responses.py
# the same with --check: today's live streams still have the recorded shape
```

## Deploy order

Deploy the backend first: an older backend fails the contract check (`backend.incompatible`). The models raised
`MINIMUM_BACKEND_CONTRACT_VERSION` to 1.9.0; its later values are listed in
[The backend's internal API](backend-contract.md#minimum-contract-version).
