# Development and testing

How the repository is laid out and how to build, check and test the worker on a workstation: the local commands, the
Docker stages, the integration tests, the image check and the tools that record test fixtures. The settings a run
needs are in [Configuration](configuration.md); how a change reaches production is in
[Delivery and deployment](deployment.md).

## Repository layout

| Path | Holds |
|---|---|
| `gmshield_worker/main.py` | the supervisor (`python -m gmshield_worker.main`): start-up order, backend checks, shutdown |
| `gmshield_worker/settings.py` | the settings check |
| `gmshield_worker/log.py` | JSON log lines and W3C trace context |
| `gmshield_worker/health.py` | the health file and `python -m gmshield_worker.health` (the image's `HEALTHCHECK`) |
| `gmshield_worker/workdir.py` | emptying the work folder, each step's own folder and the sweep thread |
| `gmshield_worker/backend/` | the internal API: `client.py` (one client per request), `files.py` (a claimed job's input and output files, streamed), `contract.py` (minimum contract version), `generated/` (generated, not committed) |
| `gmshield_worker/models/` | the one way to a model: `providers.py` (the providers, the claim's `ModelChoice`, base URLs and keys), `chat.py` (`chat_model`: `ChatOpenAI`, `ChatAnthropic` or the fake), `output.py` (the uniform events, the citation markers, the typed failures), `fake.py` (the fake chat model), `structured.py` (`structured_call`, one structured answer) and `documents.py` (the document delimiter); the only place a provider SDK is imported |
| `gmshield_worker/lanes/` | the work lanes: `consumer.py` (the loop both lanes share), `interactive.py`, `ingestion.py`, `renewal.py`, `streams.py` (Redis), `handlers.py` (handlers by kind), `answer.py` (`question.answer`) and `batches.py` (its event batches), `draft.py` (`content.draft`), `turn.py` (`conversation.turn`), `search.py` (`library.search`), `conflict.py` (`rule.check`), `balance.py` (`balance.check`), `advice.py` (`proposal.advice`), and `probe.py`, `question.py` and `model_probe.py` (test mode only: `probe`, `test.question`, `test.model`) |
| `gmshield_worker/ingestion/` | ingestion steps: `step.py` (the `ingestion` handler, dispatch on the stage), the stages' children `clean.py` (pikepdf), `images.py` (Pillow, pi-heif and pikepdf), `triage.py` (pypdfium2), `layout.py` (Docling; pypdfium2 and Pillow for the page pictures), `ocr.py` (OpenCV, Docling and Tesseract) and `text.py` (standard library), `passages.py` (the in-process passages cutter; a PDF's bookmarks come from `clean.py bookmarks`), `records.py` (the records step's model call and its checks), `sandbox.py` (the child's sandbox: environment, seccomp filter, deadline), `errors.py` (failure codes); `PIPELINE_VERSION` in `__init__.py` |
| `gmshield_worker/retrieval/` | the index: `recipe.py` (`INDEX_RECIPE`), `embedding.py` (embeddinggemma through Ollama), `keywords.py` (the keyed keyword vector), `store.py` (the Qdrant collection `passages`), `indexing.py` (the `index.*` handlers); the search: `search.py` (`find_passages`, `find_sources`, `rank_tiers`) |
| `gmshield_worker/agents/` | the agents: `graphs.py` (`compile_graph`, the only place a LangGraph graph is compiled; `AnswerWithTools`, the model-and-tools node), `tools.py` (`read_passages`, read-only under the job's grant) |
| `contracts/internal.json` | the worker's copy of the backend's internal OpenAPI document |
| `tools/generate_client.py` | generates the client from `contracts/internal.json` |
| `tools/record_embeddings.py` | records (or `--check`s) the real embeddinggemma vectors of the retrieval fixtures |
| `tools/record_model_responses.py` | records (or `--check`s) the real Azure OpenAI streams of the model fixtures, on roberto-server |
| `tests/` | unit tests; `tests/image/` runs only inside the production image, `tests/integration/` only beside a Redis (the `integration` stage); `tests/fixtures/retrieval/` the retrieval fixtures and their recorded vectors (SRD 5.2.1 passages, CC-BY-4.0, attribution in `ATTRIBUTION.txt`); `tests/fixtures/models/` each provider's HTTP streams, replayed by `tests/model_fixtures.py` |

## Local checks

With uv 0.13.6 or later (uv uses Python 3.14 from the system or downloads it):

```sh
uv sync --locked
uv run python tools/generate_client.py
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest                      # tests/image is left out: it runs in the image
```

The client must be generated before the first run and after every change of `contracts/internal.json`
([The backend's internal API](backend-contract.md#the-generated-client)). Each `uv run pytest` leaves its temporary
folders under the system's temporary folder (`pytest-of-<user>`); the tests that generate large PDFs make them big,
so clear them when space runs short.

## The images

```sh
docker build --target test .
docker build --target test-reports --output type=local,dest=out .   # out/junit/, out/coverage.xml
docker build -t gmshield-worker .
docker run --rm --network none --read-only --tmpfs /tmp gmshield-worker python /app/tests/image/test_image.py
docker build --target integration -t gmshield-worker-it .              # the integration tests, beside a Redis:
docker network create wk-it
docker run -d --name wk-it-redis --network wk-it --network-alias redis redis:8.10.3-alpine
docker run --rm --network wk-it -e GMSHIELD_MODE=test gmshield-worker-it   # exit 0: passed
```

## Integration tests

The integration tests (`tests/integration`) run the lanes against a real Redis as an account with
exactly the production worker ACL, with the internal API stood in: claim, run, report and
acknowledge; a claim without an answer leaves the message pending; the take-over at start; a lane
that waits for the group and resumes after Redis is flushed; and the commands the account refuses.
Locally: `GMSHIELD_REDIS_HOST=127.0.0.1 GMSHIELD_REDIS_PORT=<port> uv run pytest -o addopts= tests/integration`.

## The image check and the production image

The image check asserts that the work and health folders are owned by the worker, mode 0700 and
writable under `--read-only`, that Tesseract lists `por` and `eng` and that Docling converts a small
generated PDF, with Tesseract as its OCR engine, with no network. The production image runs as UID
10001, writes only to `/tmp`, `/var/lib/gmshield-worker/work` and `/run/gmshield-worker`, all three volumes and the last two
owned by the worker with mode 0700 (so its root filesystem can be read-only), has no `EXPOSE`, no
pip and no compiler, and sets `HF_HUB_OFFLINE=1` and `DOCLING_ARTIFACTS_PATH=/opt/docling-models`.
Docling's `layout` and `tableformer` models are downloaded into `/opt/docling-models` when the image
is built.

## Running with the rest of GMshield

To run the worker with the rest of GMshield, use the shared development setup in
`GMshield-backend/dev` (`dev/start`), which starts the worker after the backend.
To start it alone by hand, copy [`.env.example`](../.env.example) to `.env`, fill in the secrets and pass it with
`docker run --env-file .env` ([Configuration](configuration.md)).

## Recorded fixtures

Two kinds of tests replay real outputs that were recorded once and committed.

| Fixtures | Tool | When to record again | Details |
|---|---|---|---|
| `tests/fixtures/retrieval/vectors.json`: the embeddinggemma vectors of the retrieval fixtures | `tools/record_embeddings.py` (through Ollama, `GMSHIELD_OLLAMA_URL` or `http://localhost:11434`) | after changing a fixture, the prompts or the embedding model | [The index and retrieval](retrieval.md#finding-the-passages-that-answer-a-question) |
| `tests/fixtures/models/`: each provider's HTTP streams | `tools/record_model_responses.py` (on roberto-server, inside the worker image) | after a change in a provider's stream format | [Models and agents](models-and-agents.md#recorded-streams) |

Both tools take `--check`, which compares the committed recording with the live service. The SRD 5.2.1 excerpts in
`tests/fixtures/retrieval/` are under CC-BY-4.0; their attribution is in `ATTRIBUTION.txt` there.
