# GMshield-worker

The AI worker of GMshield, an assistant for tabletop RPG game masters (GMs). It reads the materials a GM uploads
(PDFs, text files, photos of pages), indexes them, and answers questions and drafts new content from them, citing
its sources.

The worker opens no listening port. It takes jobs from Redis, calls only the backend's internal API, and downloads
nothing at run time: the OCR data and the Docling models are inside the image.

## How it fits in GMshield

| Application | Role |
|---|---|
| [GMshield-frontend](https://github.com/GMshield/GMshield-frontend) | Next.js; the only public application |
| [GMshield-backend](https://github.com/GMshield/GMshield-backend) | Java and Spring Boot; the REST API and the system of record |
| **GMshield-worker** (this repository) | Python; ingestion, OCR, the index, retrieval and the model calls |
| [GMshield-pipeline](https://github.com/GMshield/GMshield-pipeline) | the self-hosted CI/CD that builds, tests and deploys all of them |

The backend owns every decision about data: it creates the jobs, decides the retries, works out what a job may read
(its scope), chooses the model provider, and stores every result encrypted. The worker does the heavy work of one
job at a time and reports back:

1. The backend adds a job to one of two Redis streams.
2. The worker reads it, claims the job from the backend and receives a grant for that job only.
3. It runs the job, renewing the claim while it works, and reads and writes the job's data through the backend.
4. It reports the outcome: done with a result, or failed with a code. The backend alone decides whether to retry.

## Stack

| What | Version |
|---|---|
| Python, managed with uv | 3.14.10, uv 0.13.6 |
| Docling (layout and tables), with torch CPU builds | 2.145.0 |
| Tesseract (OCR; Portuguese, English, orientation) | 5.5.0 |
| LangChain (core, OpenAI, Anthropic) and LangGraph | 1.7.x, 1.2.19 |
| qdrant-client (the index, over REST) | 1.20.0 |
| redis-py (the job streams) | 8.1.0 |
| pikepdf, pypdfium2, pi-heif (PDF cleaning, rendering, HEIC) | 10.17.0, 5.14.0, 1.4.0 |
| ruff, mypy, pytest | 0.17.3, 2.4.1, 9.2.0 |

Every dependency is pinned, and a version is adopted only when it is at least two weeks old. The full table, the
update rule, the licence notes and the approved exceptions are in
[docs/dependencies.md](docs/dependencies.md).

## Structure

| Path | Holds |
|---|---|
| `gmshield_worker/main.py` | the supervisor: start-up order, backend checks, shutdown |
| `gmshield_worker/settings.py`, `log.py`, `health.py`, `workdir.py` | the settings check, JSON logs, the health file, the work folder |
| `gmshield_worker/backend/` | the client of the backend's internal API (generated from `contracts/internal.json`) |
| `gmshield_worker/lanes/` | the two work lanes and the handler of each job kind |
| `gmshield_worker/ingestion/` | the ingestion stages and the sandbox of their child processes |
| `gmshield_worker/retrieval/` | embeddings, the keyword vector, the Qdrant collection, indexing and search |
| `gmshield_worker/models/` | the one way to a model: providers, chat models, uniform output, the fake model |
| `gmshield_worker/agents/` | the LangGraph graphs and their read-only tools |
| `contracts/internal.json` | the worker's copy of the backend's internal OpenAPI document |
| `tools/` | the client generator and the tools that record test fixtures |
| `tests/` | unit tests, plus the tests that run inside the image and beside a Redis |

## What it does

### Two lanes

The worker reads two Redis streams, one per lane, so a question never waits behind a long ingestion.

| Lane | Jobs at once | Job kinds |
|---|---|---|
| interactive | 2 by default (`GMSHIELD_INTERACTIVE_CAPACITY`) | questions, drafts, checks, the library search |
| ingestion | 1 | ingestion steps and index changes |

Details: [docs/runtime.md](docs/runtime.md).

### Ingestion

An uploaded material goes through a chain of steps. Each step is one job, and each stage that parses a file runs in
a sandboxed child process.

1. **Clean.** A PDF loses its active content (JavaScript, attachments, actions) and is split into batches of 20
   pages. Photos are first decoded and assembled into one PDF; a text or Markdown file is cut into pages.
2. **Triage.** Each page is classified: it has a text layer, or it is an image.
3. **Layout or OCR.** Docling reads the text pages; image pages are straightened and read with Tesseract. Each page
   also gets a page view (a picture and its lines).
4. **Passages.** The page texts are cut into passages with their section path, using the PDF's bookmarks and
   headings.
5. **Records.** A model extracts structured records (rules, spells, items and the types the GM approved) from the
   passages, and proposes new record types and terms.

A page that cannot be read is reported as unreadable and never fails the whole material.
Details: [docs/ingestion.md](docs/ingestion.md).

### The index and retrieval

Accepted passages and records are embedded with embeddinggemma (through Ollama) and stored in one Qdrant collection,
each point with a dense vector and a keyword vector whose tokens are numbered under the owner's key. No text reaches
Qdrant.

A search embeds the question, queries each tier of the GM's library (the campaign, its system, optionally the GM's
other materials) with dense and keyword search fused by reciprocal rank fusion, and adds the passages that are not
indexed yet through a keyword fallback. The text of what was found is then read from the backend, which checks every
id against the job's scope. A follow-up question in a conversation ("and at level 5?") is first rewritten by the
model into a query that stands alone, for the search only; the answer still gets the GM's own words. Details:
[docs/retrieval.md](docs/retrieval.md).

### Conversation and creation jobs

| Job kind | What the GM gets |
|---|---|
| `question.answer` | a streamed answer drawn from the library, with a citation after each statement |
| `content.draft` | a draft of new content (a rule, a creature, an encounter, a character, an item, a part of a story) from what the GM states or dictates, uncited, and from the campaign's sources, cited |
| `conversation.turn` | the worker decides whether the request is a question or a draft (content the GM asks for, dictates or asks to keep, in any area), then runs it |
| `library.search` | the passages and records that match a search, with no model call |
| `rule.check` | the rules in play that a new rule disagrees with |
| `balance.check` | how a piece of content compares with content of the same level |
| `proposal.advice` | a suggestion to rename, merge or reject a proposed record type or term whose name is taken |

A chat keeps its thread: the model reads the last six turns as written and a running summary of the older ones,
which the worker updates with one small model call after an answer, each time four turns have left that window. The summary is
context only, never a source.

When sources disagree, the campaign's version leads. The model's own knowledge is used only when the GM turns it on,
and is marked as such. Details: [docs/conversation-jobs.md](docs/conversation-jobs.md).

### Model providers

The worker can call Azure OpenAI, OpenAI and Anthropic through LangChain, and every agent is a LangGraph graph that
lives in memory for one job. The backend chooses the provider and model of each attempt; the worker never chooses
one and never falls back to another. Every call yields the same events (text, citations, usage) and the same
failure codes, whatever the provider. In test mode a deterministic fake model stands in for all three.
Details: [docs/models-and-agents.md](docs/models-and-agents.md).

## Install, run and test

You need uv 0.13.6 or later (it uses Python 3.14 from the system or downloads it) and, for the images, Docker.

```sh
uv sync --locked
uv run python tools/generate_client.py    # the backend client, generated and never committed
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest
```

The images:

```sh
docker build --target test .              # generates the client, runs ruff, mypy and pytest
docker build -t gmshield-worker .         # the production image
docker run --rm --network none --read-only --tmpfs /tmp gmshield-worker python /app/tests/image/test_image.py
```

The worker is of little use alone. To run it with the rest of GMshield, use the shared development setup in
`GMshield-backend/dev` (`dev/start`), which starts the worker after the backend. To start it by hand, copy
[`.env.example`](.env.example) to `.env`, fill in the secrets and pass it with `docker run --env-file .env`.

The integration tests, the image check and the fixture recording tools are in
[docs/development.md](docs/development.md).

## Configuration

Everything is set by environment variables; [`.env.example`](.env.example) lists them all with their defaults.

| Setting | Meaning |
|---|---|
| `GMSHIELD_BACKEND_URL` | the backend's address |
| `GMSHIELD_WORKER_CREDENTIAL` | the worker's credential for the internal API (secret) |
| `GMSHIELD_REDIS_HOST`, `_PORT`, `_USERNAME`, `_PASSWORD`, `_TLS` | Redis and the worker's account on it |
| `GMSHIELD_OLLAMA_URL` | Ollama, for the embeddings |
| `GMSHIELD_QDRANT_URL`, `GMSHIELD_QDRANT_API_KEY` | Qdrant |
| `GMSHIELD_AZURE_OPENAI_API_KEY` and `_BASE_URL`, `GMSHIELD_ANTHROPIC_API_KEY`, `GMSHIELD_OPENAI_API_KEY` | the model providers; at least one key is required |
| `GMSHIELD_INTERACTIVE_CAPACITY` | interactive jobs at once (default 2) |
| `GMSHIELD_SEARCH_QUERY_REWRITE` | `true` (default) or `false`: search a follow-up question with its standalone query |
| `GMSHIELD_CONVERSATION_SUMMARY` | `true` (default) or `false`: keep a running summary of a chat's older turns |
| `GMSHIELD_WORK_DIR` | the work folder (default `/var/lib/gmshield-worker/work`) |
| `GMSHIELD_MODE` | unset, or `test` (set only by the pipeline: no secrets, the fake model) |

A missing or invalid setting stops the start with exit status 78 and a log line that names the setting, never its
value. Secrets may also come as files. The full reference is in [docs/configuration.md](docs/configuration.md).

## Security

- **No port.** The worker listens on nothing; its health is a file checked by the image's `HEALTHCHECK`.
- **One way out.** It calls only the backend's internal API, Redis, Qdrant, Ollama and the chosen model provider,
  with TLS verified against GMshield's private certificate authority where it applies.
- **A grant per job.** Library text is read only through the backend, under the grant of the job that needs it.
- **Sandboxed parsing.** Every uploaded file is parsed in a child process with an empty environment, no network (a
  seccomp filter refuses sockets) and a deadline. The worker makes itself non-dumpable first.
- **Material text is data.** Text from the library enters a prompt only as escaped data, never as instructions.
- **Quiet logs.** One JSON object per line with ids, counts and codes: never content, a secret or a URL. Any
  tracing export refuses the start.
- **A locked-down image.** It runs as an unprivileged user with a read-only root filesystem and no capabilities.
  Decrypted material lives only in the work folder, which is emptied at start and swept while running.

Details: [docs/security.md](docs/security.md).

## Documentation

| File | Holds |
|---|---|
| [docs/runtime.md](docs/runtime.md) | the start-up order, the contract check, health, logs, the lanes and the claim cycle, the handlers by job kind, shutdown |
| [docs/ingestion.md](docs/ingestion.md) | every ingestion stage in detail: clean, photos, triage, layout, OCR, text, passages, page views, records and proposals, with limits and failure codes |
| [docs/retrieval.md](docs/retrieval.md) | the index (embedding, keyword vector, the Qdrant collection, the index recipe), the index jobs, the search, the pending fallback, term resolution and the library search |
| [docs/conversation-jobs.md](docs/conversation-jobs.md) | the answer, drafts, the turn the worker decides on, the party, overrides, the rule check, the balance check and a proposal's advice |
| [docs/models-and-agents.md](docs/models-and-agents.md) | the providers and the claim's model, the chat models, the uniform output and failure codes, the agents, the fake model and the recorded streams |
| [docs/backend-contract.md](docs/backend-contract.md) | the generated client, refreshing `contracts/internal.json`, the minimum contract version, which backend version each feature needs, deploy order |
| [docs/configuration.md](docs/configuration.md) | every setting with its default and checks, test mode, secrets as files |
| [docs/security.md](docs/security.md) | the child's sandbox, the work folder, the refusal of tracing, the defences against instructions planted in a material |
| [docs/dependencies.md](docs/dependencies.md) | the pinned versions, the update rule, licence notes, approved exceptions and the security check |
| [docs/development.md](docs/development.md) | the repository layout, local checks, the Docker stages, integration tests, the image check, recorded fixtures |
| [docs/deployment.md](docs/deployment.md) | branches and delivery, the worker in production, the pipeline contract |

## License

The code is under the MIT License: see [LICENSE](LICENSE). The SRD 5.2.1 excerpts in `tests/fixtures/retrieval/`
stay under CC-BY-4.0: see their `ATTRIBUTION.txt`.
