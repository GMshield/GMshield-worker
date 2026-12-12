# Delivery and deployment

The worker is built, tested and deployed by GMshield's self-hosted pipeline on roberto-server; nothing is deployed
by hand. This page describes what each branch triggers, the contract between this repository and the pipeline, and
how the worker runs in production. Deploy orders across the applications are in
[The backend's internal API](backend-contract.md#deploy-order) and in each feature's section.

## Branches and delivery

| Branch | What happens on push |
|---|---|
| `develop` | roberto-server runs unit tests, secret scan, SAST, SCA/SBOM/IaC, image scan and an active DAST scan; the quality gate decides whether this code may go to `main`. |
| `main` | Only code that already passed on `develop` is accepted. roberto-server builds and publishes the production image, deploys it, runs a passive DAST scan, and rolls back on failure. |

Work on feature branches, merge into `develop`, then open a pull request from `develop` to `main`. A pull request
into `develop` gets a quick check on GitHub Actions (`.github/workflows/pr-checks.yml`): a Gitleaks secret scan of
the pull request's commits, with the pipeline's image.
Reports for every run are kept by the pipeline; see [GMshield-pipeline](https://github.com/GMshield/GMshield-pipeline).

## Production

In production the worker joins `gmshield-work` (the backend, Redis and Qdrant), `gmshield-model`
(Ollama on the network's gateway) and `gmshield-outbound` (the model provider), runs as 10001 with a read-only root
filesystem and every capability dropped, and finds the private authority's certificate at
`/run/gmshield/certs/ca.crt`. The backend's address is `GMSHIELD_BACKEND_URL` in `worker.env`:
`http://gmshield-backend:8080` until the deployed backend serves HTTPS; then GMshield-pipeline's
`deploy/data-credentials.sh` moves it to `https://gmshield-backend:8443`, and the worker verifies the backend's leaf against that certificate: a
backend that shows another authority's leaf, or one for another name, is unreachable to it (`backend.unreachable`,
retried), and nothing is sent to it. The `startup.checked` line says which it is (`backendTls`). `~/gmshield-ci/secrets/worker.env` holds its Redis account
(`worker`, consumer-group commands on the two work streams only), the worker's credential (the same
value as in `backend.env`, written by `deploy/data-credentials.sh`, which the owner runs on the server) and the Qdrant API key. The model
providers' keys are there too ([Configuration](configuration.md#model-provider-keys)).

The container's limits (memory, CPUs, the `ai.slice`), its networks, its volume for the work folder and the Ollama
address are set in `.gmshield/pipeline.toml`, with the measurements behind them in its comments.

## Pipeline contract

The pipeline reads [`.gmshield/pipeline.toml`](../.gmshield/pipeline.toml) and builds the multi-stage
`Dockerfile`: `test` generates the client and runs ruff, mypy and pytest; `test-reports` holds the
JUnit results and Cobertura `coverage.xml`; `integration` runs the integration tests (`[test]`: the
pipeline's integration stage runs it on `develop` beside a throwaway Redis); the production image is
the last stage. The worker has
no port (`port = 0`), so the pipeline skips staging and DAST, and a deploy is healthy when the
container is still running after 20 s: the worker keeps retrying the backend rather than exiting.
