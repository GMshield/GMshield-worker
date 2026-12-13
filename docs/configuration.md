# Configuration

The worker is configured by environment variables only, all named `GMSHIELD_…`. This page lists every setting with
its default and its checks, describes test mode, and gives the rule for secrets that come as files. A missing or
invalid setting stops the start with exit status 78 and one `startup.refused` line that names the settings, never a
value ([start-up order](runtime.md#start-up-order)).

## Settings

[`.env.example`](../.env.example) lists them with their defaults and empty secrets, for a start by hand
(`docker run --env-file .env`).

| Setting | Meaning |
|---|---|
| `GMSHIELD_BACKEND_URL` | the backend's address, `http` or `https`, without credentials (required outside test mode). An `https` address (production: `https://gmshield-backend:8443`) is verified on every call, JSON and files, chain and host name, against `/run/gmshield/certs/ca.crt` only, over TLS 1.3; without a usable certificate there the start is refused (`setting.invalid`, in both modes) |
| `GMSHIELD_AZURE_OPENAI_API_KEY`, `GMSHIELD_AZURE_OPENAI_BASE_URL` | Azure OpenAI (the key is secret): the key, and the resource's v1 URL `https://<resource>.openai.azure.com/openai/v1/` (https, that path, no query); a key without the URL is refused (`setting.missing`), a URL that is not one too (`setting.invalid`) |
| `GMSHIELD_ANTHROPIC_API_KEY`, `GMSHIELD_OPENAI_API_KEY` | Anthropic's and OpenAI's keys (secret) |
| `GMSHIELD_WORKER_CREDENTIAL` | the worker's credential for `/internal/v1` (required outside test mode; secret): 32 to 512 characters of `A-Z a-z 0-9 . _ ~ + / = -`, the same value as the backend's |
| `GMSHIELD_REDIS_HOST`, `GMSHIELD_REDIS_PORT` | Redis (the host required outside test mode; port default 6379) |
| `GMSHIELD_REDIS_USERNAME`, `GMSHIELD_REDIS_PASSWORD` | the worker's Redis account (required outside test mode; `worker` in production; the password is secret) |
| `GMSHIELD_REDIS_TLS` | `true` (default): TLS verified, chain and host name, against `/run/gmshield/certs/ca.crt`; `false` only in the development setup |
| `GMSHIELD_INTERACTIVE_CAPACITY` | interactive jobs at once, 1 to 16 (default 2); the ingestion lane runs one |
| `GMSHIELD_CONVERSATION_SUMMARY` | optional, in both modes: `true` (default) or `false`; any other value is refused (`setting.invalid`). On, a question, a draft or a turn whose claim carries at least four turns that left the history window folds them into the conversation's [running summary](conversation-jobs.md#a-running-summary-of-the-older-turns), one small call of the claim's model after the answer was written, reported with the job's outcome; off, no summary is written and no such call is made, and a summary the claim carries is still read |
| `GMSHIELD_SEARCH_QUERY_REWRITE` | optional, in both modes: `true` (default) or `false`; any other value is refused (`setting.invalid`). On, a question, a draft or a turn that comes with earlier turns is searched with its [standalone search query](conversation-jobs.md#the-standalone-search-query), one small call of the claim's model before the search; off, every question is searched as written and no such call is made |
| `GMSHIELD_OLLAMA_URL` | Ollama, for the embeddings, `http` or `https` without credentials (required outside test mode; production: `http://172.30.5.1:11434`, the `gmshield-model` gateway, set in `.gmshield/pipeline.toml`) |
| `GMSHIELD_QDRANT_URL`, `GMSHIELD_QDRANT_API_KEY` | Qdrant (both required outside test mode, the key is secret; production: `https://qdrant:6333`, written with the key by GMshield-pipeline `deploy/data-credentials.sh`); an https URL is verified against `/run/gmshield/certs/ca.crt` |
| `GMSHIELD_WORK_DIR` | optional, absolute; default `/var/lib/gmshield-worker/work`, where production mounts the named volume `gmshield-worker-work` (on the encrypted volume) |
| `GMSHIELD_HEALTH_FILE` | for tests that run the worker outside the image only; default `/run/gmshield-worker/healthy` |
| `GMSHIELD_MODE` | unset, or `test` |

### Model provider keys

Each model provider's key is optional, and outside test mode at least one is required: none refuses the start
(`setting.missing` naming the three). A key must be visible ASCII without spaces (it goes into a header). The worker
states at each claim the providers it holds a key for; the backend's `GMSHIELD_MODEL_PROVIDER` chooses the provider.
A placeholder key the worker does not really hold makes it claim jobs it cannot run (they fail with the provider's
error): leave out every key that is not real.

### Test mode

`GMSHIELD_MODE=test` is set only by the pipeline: it needs no secret, reads no model key, uses the fake model for every
provider (and states all three), uses
`http://stand-in-backend:8080` unless `GMSHIELD_BACKEND_URL` is set, Redis at `redis:6379` (or
`GMSHIELD_REDIS_HOST`/`GMSHIELD_REDIS_PORT`) without an account, a password or TLS, and the fixed,
public worker credential `gmshield-test-mode-worker-credential-not-a-secret` that the backend's test
mode knows, and the stand-ins `http://stand-in-ollama:11434` and `http://stand-in-qdrant:6333` (no key)
unless `GMSHIELD_OLLAMA_URL` or `GMSHIELD_QDRANT_URL` is set. A worker credential that is the test-mode
value is refused outside test mode.

## Secrets as files

The worker's secrets (`FILE_SECRETS` in `settings.py`: `GMSHIELD_WORKER_CREDENTIAL`,
`GMSHIELD_REDIS_PASSWORD`, `GMSHIELD_QDRANT_API_KEY`, `GMSHIELD_AZURE_OPENAI_API_KEY`, `GMSHIELD_ANTHROPIC_API_KEY`,
`GMSHIELD_OPENAI_API_KEY`) may also come as a file named after the setting in the fixed folder `/run/gmshield/secrets`,
beside `/run/gmshield/certs`. Without the folder nothing changes. Any other file in it is ignored.

- The value is the file's whole content (UTF-8) with one trailing line end (`\n` or `\r\n`) removed. It then meets
  the same checks and trimming as the same value from the environment; an empty or blank file counts as unset.
- Refused, naming the setting and never a value or a file's content: the same name both in the environment (not
  blank) and in a file (`setting.environment_and_file`); a listed file that cannot be read, is not a regular file (a
  directory, a link to nothing) or is larger than 64 KiB, or is not UTF-8 (`setting.file_unusable`); any secret file
  beside test mode (`mode.test_with_production_secret`; a secret variable beside test mode is still ignored, as before).
- A value from a file goes into the settings only, never into `os.environ`, so no child process (the parsing and OCR
  children included) inherits it.

The pipeline does not mount the folder yet: until it does, every secret comes from `worker.env`.
