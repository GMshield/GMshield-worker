# The backend's internal API

The worker talks to one service: the backend's internal API (`/internal/v1`). This page covers the generated client,
how to refresh the worker's copy of the contract, the minimum contract version the worker accepts, and which backend
contract version each feature needs. How the calls are made (credential, trace context, timeouts) is in
[Start-up, lanes and shutdown](runtime.md#backend-calls); how jobs are claimed, renewed and reported is in
[Lanes](runtime.md#lanes).

## The generated client

`openapi-python-client` generates the client and its models from `contracts/internal.json` into
`gmshield_worker/backend/generated/`, with `--meta none` and the settings in
`tools/openapi-python-client.yaml`:

```sh
uv run python tools/generate_client.py
```

The folder is git-ignored and rebuilt on every image build and before every local test run. It is
never edited, and no hand-written class describes an internal request or response (a test checks
this). The generator also writes `generated/_contract.py` with the contract's version and SHA-256,
and a test fails when the client was generated from another copy of the contract.

## Refreshing `contracts/internal.json`

The file is a copy of `GMshield-backend/openapi/internal.json`. When the backend's internal
contract changes:

```sh
cp ../GMshield-backend/openapi/internal.json contracts/internal.json
uv run python tools/generate_client.py && uv run pytest
```

When the worker needs something the new version added, raise `MINIMUM_BACKEND_CONTRACT_VERSION`
in `gmshield_worker/backend/contract.py` in the same change.

## Minimum contract version

`MINIMUM_BACKEND_CONTRACT_VERSION` in `gmshield_worker/backend/contract.py` is the oldest backend internal contract
the worker accepts: **1.41.0**. Against an older backend the worker logs one `backend.incompatible` line with both
versions, stays up, unhealthy, and keeps checking ([Contract version check](runtime.md#contract-version-check)).
A second constant, `INDEX_RECIPE_CONTRACT_VERSION` (1.12.0), only gates the statement of the index recipe at every
check.

The minimum was raised each time the worker began to need something:

| Minimum | Raised for |
|---|---|
| 1.8.0 | reading passages by id (the search) |
| 1.9.0 | the providers stated at a claim and the claim's model |
| 1.10.0 | the answer to a question (event batches) |
| 1.11.0 | the GM's stop |
| 1.13.0 | the `other` tier |
| 1.14.0 | the campaign's version leads (tier marks) |
| 1.15.0 | model knowledge when the GM turns it on |
| 1.16.0 | earlier turns as context |
| 1.17.0 | the records stage (and the usage in an outcome) |
| 1.18.0 | records in the library search |
| 1.19.0 | records in answers |
| 1.20.0 | proposals of record types and terms |
| 1.41.0 | the whole section path of an indexed passage (index recipe "3") |

## Features that need a newer backend

The features below read their inputs so that a backend at 1.20.0 still works, so they did not raise the minimum;
each is simply absent until the backend reaches the version named.

| Backend internal contract | Feature | Details |
|---|---|---|
| 1.12.0 | the index recipe stated at every check; up to 5,000 pending ids per tier | [runtime](runtime.md#start-up-order), [retrieval](retrieval.md#finding-the-passages-that-answer-a-question) |
| 1.21.0 | approved record types | [ingestion](ingestion.md#approved-record-types) |
| 1.22.0 | `index.record_removal` | [retrieval](retrieval.md#removing-a-deleted-records-point) |
| 1.23.0 | term resolution (`POST …/terms`) | [retrieval](retrieval.md#resolving-the-systems-terms) |
| 1.24.0 | `index.artifact`, `index.artifact_removal` | [retrieval](retrieval.md#indexing-a-gms-artifact) |
| 1.25.0 | `content.draft` | [conversation jobs](conversation-jobs.md#drafts-contentdraft) |
| 1.26.0 | the draft's proposal | [conversation jobs](conversation-jobs.md#the-drafts-proposal) |
| 1.27.0 | an artifact overrides a system record | [conversation jobs](conversation-jobs.md#an-artifact-overrides-a-system-record) |
| 1.28.0 | the party's size and level | [conversation jobs](conversation-jobs.md#the-partys-size-and-level) |
| 1.29.0 | `rule.check` | [conversation jobs](conversation-jobs.md#checking-a-rule-against-the-rules-in-play-rulecheck) |
| 1.30.0 | `balance.check` | [conversation jobs](conversation-jobs.md#checking-contents-balance-balancecheck) |
| 1.31.0 | `index.owner_removal` | [retrieval](retrieval.md#removing-a-deleted-accounts-points) |
| 1.34.0 | `conversation.turn` | [conversation jobs](conversation-jobs.md#a-turn-the-worker-decides-on-conversationturn) |
| 1.35.0 | `proposal.advice` | [conversation jobs](conversation-jobs.md#advice-on-a-proposal-whose-name-is-taken-proposaladvice) |
| 1.36.0 | `rules` as a `conversation.turn` area (a description only) | [conversation jobs](conversation-jobs.md#a-turn-the-worker-decides-on-conversationturn) |
| 1.37.0 | the conversation's running summary (`summary`, `unsummarized`, `summaryThrough`; `conversationSummary`) | [conversation jobs](conversation-jobs.md#a-running-summary-of-the-older-turns) |
| 1.38.0 | the own-content mark (`ownContent` in the input; a `tier` event of the word `own`) | [conversation jobs](conversation-jobs.md#the-own-content-mark) |
| 1.39.0 | the whole sections of the passages found (`POST …/passages/sections`) | [retrieval](retrieval.md#different-passages-and-whole-sections) |
| 1.40.0 | the mark of a text that holds rolled dice (`rolls` in the input; a `tier` event of the word `roll`) | [conversation jobs](conversation-jobs.md#dice) |
| 1.42.0 | the whole chapter of a passage (`POST …/passages/chapters`), read by a character creation draft | [retrieval](retrieval.md#whole-chapters-and-entries) |

## Deploy order

A change that spans the contract is deployed in the order its section states. The general rules:

- When the worker needs something new from the backend (the minimum is raised), deploy the backend first.
- When the backend only starts creating a job kind the worker already knows, deploy the worker first: an older worker
  fails an unknown kind with `worker.unknown_kind`.
- The frontend comes last when it is what turns a feature on.
