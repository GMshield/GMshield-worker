# The index and retrieval

The worker is the only reader and writer of Qdrant. It embeds passages and records with embeddinggemma through
Ollama, keeps one collection (`passages`) with a dense and a keyed keyword vector per point, and searches it for
questions, drafts, checks and the library search. This page covers the index jobs, the search, the pending-passage
fallback, term resolution and the library search, with their limits and failure codes. The code is in
`gmshield_worker/retrieval/` and `gmshield_worker/lanes/search.py`.

## Indexing an accepted material

Indexing follows AD-10 and needs a backend at contract 1.7.0 or later.

Every claim states the
worker's `INDEX_RECIPE` (`retrieval/recipe.py`; bump it on any change to the model, the embedding input, the
splitting or the keyword scheme): the backend re-indexes each source recorded under another one. From backend
contract 1.12.0 the supervisor also states it at every check (start-up step 5), so indexing starts right after a
deploy, not at the first job claimed ([start-up step 5](runtime.md#start-up-order)). A run that fails stays not indexed: the backend keeps its passages in the
keyword fallback's `pending` and retries the failed run alone every 10 minutes, at most 3 times. The worker is the
only reader and writer of Qdrant.

- `index.change`: the claim input is `{source, owner, kind, language, tokenKey}` and exactly one of `passages` or
  `records`, the name of the run's input. A passages run (at most 200 passages) is read whole from the input
  `passages`, JSON Lines `{id, ordinal, page, title, sectionPath, text}`. Four at a time (`BATCH`), each passage is embedded by
  `embeddinggemma:300m` through `POST {GMSHIELD_OLLAMA_URL}/api/embed` (plain httpx; input
  `title: {section path or "none"} | text: {text}`, `truncate: false`). Questions go first: within the worker, no index
  call (a batch, or one passage or one part of a split passage) starts while a question's embedding waits or runs
  (`QUESTIONS_FIRST`, one gate shared by every `Embedder`), waiting at most 10 s (`INDEX_WAIT_SECONDS`) before it
  goes anyway. Ollama embeds one request at a time (about 0.6 s a passage), so a question waits behind at most one
  batch of 4. The gate holds within one worker process: that bound assumes one worker process per Ollama, as
  deployed. Neither the batch size nor the gate is part of the index recipe. When Ollama refuses an input as longer
  than the context, the passage is split in two by `ingestion.passages.split`, each half embedded with the same
  title and split again if refused, at most 4 times deep, and its vector is the L2-normalized mean of its parts:
  nothing is cut silently. The keyword vector folds the text (NFKC, casefold, diacritics stripped), takes its
  Unicode word tokens and numbers each by the first 4 bytes, big-endian, of HMAC-SHA256 under the owner's
  `tokenKey`, valued by BM25's term weight `tf·(k1+1) / (tf + k1·(1 - b + b·L/AVG))` (k1 = 1.2, b = 0.75, L the
  passage's token count, AVG = 250, a fixed, corpus-independent average) under index recipe "2"; under "1" each
  token was valued by its count. Qdrant applies the `idf` modifier. While a deploy's recipe "2" re-indexes, the
  points still under "1" carry raw counts, so a search may mix the two weightings until every source is re-indexed.
  Index recipe "3" indexes a passage under its whole section path (`indexing.section_line`, "Classes > Cleric > Level 2:
  Channel Divinity", at most 300 code points, the outermost titles left out first), in the embedding's title slot and
  before the text in the keyword vector. Under "2" it was the last title alone, in the embedding only, so a feature
  that twelve classes have did not say whose it was. It needs a backend at internal contract 1.41.0 (`sectionPath`),
  now the minimum.
  Each passage is upserted as one point (id: the passage id; vectors `dense` and `sparse`; payload exactly
  `{owner, source, kind, page, language}`). The result is `{indexRecipe, points}`.
- The records run: when an accepted version has records, its index set also holds runs of its
  records, about 200 each, cut by the backend at a page's end. The input `records` holds JSON Lines `{id, page, type,
  name, fields: [{name, value}]}` (the record's first page and its core type's key), checked by
  `indexing.read_records` (a UUID id once, a page within 1 to 1,000,000, a record type key — one of the eight core
  keys or an approved type's, `indexing.RECORD_TYPE_KEY` — a non-empty
  name, fields as name/value strings; anything else is `index.input_invalid`). Each record is embedded as
  `title: {name} | text: {lines}`, its fields as `name: value` lines (its name alone without fields), name and lines
  cut together to 16,384 code points; its keyword vector covers the same name and lines. Its point's id is the
  record's id and its payload exactly `{owner, source, kind, page, language, record_type}`: no name, field or text.
  Records did not bump the recipe (`recipe.py` says why). Failures and retries are a passages run's; once a records
  run's retries are spent, the backend's next reconcile cuts only the records runs again, never the passages. The
  version records its recipe only once its records runs are done too. A question's passages search ignores record
  points, the [library search](#library-search) finds them, an answer finds them in a
  [records search of its own](#records-in-answers), and the backend's indexing notices count passages only.
- The collection `passages` is created when missing: `dense` (768, cosine), `sparse` (`idf`), a tenant keyword index
  on `owner` and keyword indexes on `source` and `record_type` (a missing index is added to an existing
  collection). A question's search filters every query and prefetch on `record_type` being empty (Qdrant's
  `is_empty`), so it never answers a record's id; the [library search](#library-search) does not. Qdrant is reached over REST
  at `GMSHIELD_QDRANT_URL` with its API key, an https URL verified against `/run/gmshield/certs/ca.crt`, one client
  per job.
- `index.removal`: the claim input is `{source, owner}`; the points go by a filter on both, never by ids, so a
  version's record points go with its passage points. Safe to repeat.
- Failures: `index.input_invalid` and `index.passage_too_long` with `retry: false`; `index.embedding_unavailable`
  (Ollama), `index.store_unavailable` (Qdrant) and `index.input_unavailable` (the backend's input route) for the
  backend to retry; a re-run upserts the same ids. Lines carry ids, counts and codes only; the token key is held with
  `repr=False` and no text, title or token reaches Qdrant, Redis or a log.
- Deploy the backend first: an older backend fails the claim body's contract check (`backend.incompatible`).

## Indexing a GM's artifact

Artifacts are indexed from backend internal contract 1.24.0, with no pipeline or recipe bump. Two
job kinds, run by the existing handlers (`lanes/handlers.py`): `index.artifact` (`indexing.ARTIFACT`) by
`indexing.IndexChange`, as a records run of one record: the claim input is `{source, owner, kind: "artifact",
language: null, tokenKey, records}` (the source is the artifact's id) and its input one line `{id, page: 1, type,
name, fields}`, the artifact's content as a last field named `content`, so its point (id and source the artifact's
id, `kind` `artifact`, page 1, its `record_type`) is embedded and keyword-indexed like any record's, the text cut at
`RECORD_TEXT_LIMIT`; `index.artifact_removal` (`indexing.ARTIFACT_REMOVAL`) by `indexing.IndexRemoval`, which deletes
every point of that owner's source. The backend lists a campaign's artifacts among the campaign tier's sources of a
question only, and serves one through `POST …/records` as a campaign-tier record of page 1 (its content the last
field): the answer finds, reads and cites it as any record, by `recordId`. Only a backend at 1.24.0 creates either
kind, so `MINIMUM_BACKEND_CONTRACT_VERSION` stays 1.20.0; deploy this worker first, then the backend, then the
frontend.

## Removing a deleted record's point

Only a backend at internal contract 1.22.0 creates this kind; there is no pipeline or recipe bump.

The job kind `index.record_removal` (`indexing.IndexRecordRemoval`): the claim input is `{owner, source,
ids}`, 1 to `indexing.MAX_REMOVAL_IDS` (100) distinct record ids (UUIDs). Their points are deleted by a filter on the
owner, the source and the ids together (`PassageStore.remove_points`, Qdrant's `HasIdCondition`), so a point of
another owner or source stays whatever its id; a repeat deletes nothing more, and the result is `{}`. An input that
is not the backend's fails with `index.input_invalid` and `retry: false`; Qdrant down fails with
`index.store_unavailable`, which the backend retries. `index.record_removal_done` names the job, the source and the
number of ids it named (`ids`). A new kind rather than ids on `index.removal`, which an older worker would read as
"the whole source". Only a backend at 1.22.0 creates the kind, so `MINIMUM_BACKEND_CONTRACT_VERSION` stays 1.20.0;
deploy this worker before the backend, then the frontend.

## Removing a deleted account's points

Only a backend at internal contract 1.31.0 creates this kind; there is no pipeline or recipe bump.

The job kind `index.owner_removal` (`indexing.IndexOwnerRemoval`): the claim input is `{owner}`, the
account's id. Every point whose `owner` matches goes, by a filter on the owner alone (`PassageStore.remove_owner`,
served by the tenant index on `owner`), whatever its source or kind; a repeat deletes nothing more, and the result is
`{}`. An input that is not the backend's fails with `index.input_invalid` and `retry: false`; Qdrant down fails with
`index.store_unavailable`, which the backend retries (it destroys the account's data key only once this job is
done). `index.owner_removal_done` names the job and the owner id. Only a backend at 1.31.0 creates the kind, so
`MINIMUM_BACKEND_CONTRACT_VERSION` stays 1.20.0; deploy this worker before the backend, then the frontend.

## Finding the passages that answer a question

The search follows AD-10 and needs a backend at contract 1.8.0.

`retrieval/search.py` `find_passages` runs for an interactive job whose claim input is the backend's question input
(`Scopes.questionInput`): `{question, owner, tiers: [{tier, sources, pending}], tokenKey}`, `question` 1 to 4,000
characters (code points), the tiers in order (campaign, system, then other from backend contract 1.13.0), `sources`
the allowed version ids, `pending`
the ids of the tier's passages that are not indexed (their index change has not ended or failed; the backend lists
at most the first 5,000, 100 before backend contract 1.12.0),
`tokenKey` Base64 of the owner's 32-byte token key. Provider, model and tier come with the claim's `model`
2.10), never with the input; nothing here calls a model. For a question that comes with earlier turns, an answer and
a draft hand `find_sources` a copy of the input whose `question` is the question's
[standalone search query](conversation-jobs.md#the-standalone-search-query): a follow-up rewritten by the claim's
model to stand alone (`lanes/standalone.py`, one call before the search; any failure leaves the question as
written). Everything below reads that text as the question; the prompt keeps the GM's own.
- When no tier has a source the answer is an empty list, with no embedding, no Qdrant query and no passages call.
- The question is embedded as at indexing (`embeddinggemma:300m`, `truncate: false`, normalized) under the query
  prompt `task: search result | query: {question}`; its keyword vector is `query_vector(question, tokenKey)`, the
  same token numbers each valued 1. The query side is not part of the index recipe.
- Per tier with sources, one `query_points` call: a dense and a sparse prefetch (40 each) fused by Qdrant's RRF
  (`FusionQuery(Fusion.RRF)`), 24 points (`CANDIDATES`; 8 different ones are handed over,
  [Different passages and whole sections](#different-passages-and-whole-sections)), the filter `owner == the job's owner AND source IN the tier's sources AND
  record_type is empty` (passages only) on the query and on each prefetch. A question with no
  keyword token has no sparse prefetch. No payload or vector is read back.
- Pending: once every tier is searched, the first 5,000 (`MAX_PENDING`) `pending` ids of each tier, in input order,
  are read by id in pages of 100 (`PAGE`, the backend's most per passages call), at most 8 at a time (`PARALLEL`),
  the tiers' pages in turns (campaign, system, other, campaign, ..., then the rest of the longer ones), under one
  deadline 1.5 s (`PENDING_BUDGET_SECONDS`) after the question's first pending read, every tier together
  (`read_pending`), so
  the first words stay within NFR-14's 5 s: no page starts after it, and a page not back by it is dropped, never
  waited for. A page that fails before the deadline fails the search as one read did. Each page is tokenized as it
  comes back, in its read's thread and so inside the deadline: each passage keeps only the question's distinct folded
  tokens of two characters or more (`question_terms`, from `keywords.tokens`, never an HMAC) that it contains. After
  the deadline only the counting runs: each token weighs BM25's ln(1 + (N - df + 0.5) / (df + 0.5)), N the pending
  passages read for the question (every tier) and df how many contain it (`rarity`); passages are ordered by the
  weight of the rarest question token they contain, then by the sum of their tokens' weights, so the passage naming
  what the question is about ("tarrasque") comes before those sharing several commoner words ("challenge",
  "rating"); a passage with no token is dropped, and ties keep input order (`rank_pending`). That ranking is fused with the tier's
  Qdrant results as a third RRF list (a pending id at rank r scores 1/(r + 2), Qdrant's constant), 24 ids; an id
  found both ways is one entry whose scores add up, as RRF does. The ids not read (past the cap, in pages the
  deadline left out, or in pages it dropped) are skipped and logged as a count per tier
  (`retrieval.pending_skipped`; `pendingFetched` and `pendingSkipped` in `retrieval.search_done`). A question with no
  token of two characters or more reads no pending passage, since none could match.
- The text of every found id, in rank order, campaign tier first, comes from one passages call; the first 8 (`LIMIT`)
  of each tier whose texts differ, with the rest of their sections, are the handed-over list
  `[{id, tier, text, sectionPath, page}]`. Library text reaches the worker by the backend's routes only.
- Failures: `retrieval.embedding_unavailable` (Ollama), `retrieval.store_unavailable` (Qdrant) and
  `retrieval.passages_unavailable` (the passages route down, or an answer out of the contract) for the backend to
  retry; `retrieval.question_too_long` (refused by the model), `retrieval.input_invalid` and a refusal of the
  passages route with its own code (`scope.passage_refused`, ...), or `retrieval.passages_refused` when it names none,
  with `retry: false`. Lines carry ids, counts and timings (`retrieval.search_done`: `embedSeconds`,
  `searchSeconds`, `pendingSeconds`, `rankSeconds` for the counting after the pending deadline when pending passages
  were read, and `readSeconds`), never the question, a text or the key.
- In production the search runs inside `question.answer` and the other conversation jobs
  ([Conversation and creation jobs](conversation-jobs.md)). The test-mode kind `test.question` (`lanes/question.py`)
  runs `find_passages` and reports the handed-over ids, `{ids: [...]}`.
- Tests (`tests/test_search.py`) use Qdrant's local mode and the real embeddinggemma vectors of a fixed fixture set
  (`tests/fixtures/retrieval/`: SRD 5.2.1 passages in English, Portuguese passages written for the tests, and their
  questions), recorded once through the Ollama tunnel (rounded to 7 decimals) and committed; an input that was not
  recorded fails the test. Re-record after changing a fixture, the prompts or the model, and check the recording
  against the live model:

  ```sh
  uv run python tools/record_embeddings.py           # rewrites tests/fixtures/retrieval/vectors.json
  uv run python tools/record_embeddings.py --check   # expected: the largest difference is within 1e-4
  ```

  Ollama is `GMSHIELD_OLLAMA_URL`, else `http://localhost:11434` (the `roberto-server` SSH alias forwards it).

## Different passages and whole sections

Whole sections need a backend at internal contract 1.39.0; without it the search works as before. No pipeline version
or index recipe changes: both work on books already accepted, with no reprocessing.

A book's entry is cut into several passages, so a hit on a monster's "Actions" has no armor class; and a book uploaded
twice in a system used to fill half of a tier's 8 places with repeated texts. `retrieval/sections.py` answers both,
for a question and a draft (`search.find_sources`):

- **Different passages** (`distinct`). Each tier's ranking is 24 ids long (`search.CANDIDATES`; the first 8 are the
  ones a limit of 8 gave), read in the one passages call. In rank order, a passage whose text repeats one before it in
  its tier (`keywords.flat`: folded, white space as one space) is dropped and the next takes its place, until the
  tier has 8 (`LIMIT`). `repeatedTexts` in `retrieval.search_done` counts the dropped ones.
- **Whole sections** (`whole_sections`, `expand`). The passages kept are sent in one call to `POST …/passages/sections`
  (`JobsApi.passage_sections`). The backend answers each one's section: its neighbours under the largest section path
  around it that holds at most 8,000 code points. The worker works out no section itself. The missing pieces are put
  beside the passage that brought them, in reading order, each once; another found passage of the same section moves
  there too, so the entry reads as one. Every piece is an ordinary handed passage: its own id, tier, page and path, cited
  as any other, and named in `retrieval.search_done`'s `ids`.
- **The budget.** At most 24,000 code points (`SECTION_BUDGET`) are added to a job, every tier together. They go to each
  tier's best passage first (the campaign's, the system's, the other's, then each one's second, ...). A section's missing
  pieces are added all or none; one that does not fit is left out and a smaller one after it may still fit. What the
  search found is never dropped. A piece whose text its tier already holds under the same place (one path ends with the
  other: the twin of a book, perhaps read by an older pipeline) is neither added nor counted.
- **Optional.** The call is waited for 1 s at most (`SECTIONS_BUDGET_SECONDS`). A 404 (a backend before 1.39.0), a
  refusal, a failure, an answer out of the contract or a timeout leaves the passages as the search found them, with one
  line `retrieval.sections_unavailable` (`reason`, `status`, `sectionsSeconds`). `MINIMUM_BACKEND_CONTRACT_VERSION`
  stays 1.20.0; the backend and this worker may be deployed in either order.
- **Nothing else counts passages.** The prompt has no cap on the number of passages or on its size: earlier turns, the
  summary and the records are written whole beside them, so a longer list pushes nothing out. The event batches, the
  citation markers and the backend's references work by id.
- `retrieval.sections_done` carries counts only: `asked`, `sections` (those that added a piece), `added`, `addedText`
  (code points), `leftOut` and `sectionsSeconds`.
- A draft's planned queries ([the search plan](conversation-jobs.md#the-search-plan)) complete the sections of what each
  adds, within 8,000 code points a query (`GUIDANCE_SECTION_BUDGET`), and so does the search of a name alone. Both look
  past their first passages with a condition (`search.Deeper`); one such passage handed over already brings the rest of
  its section too, which the first search may have had no room for.
- Not touched: the draft's two fixed guidance passes, the library search, the records search, and the rule and balance
  checks, which read records and no passage. `test.question` hands over different passages but asks for no section.
- Tests: `tests/test_sections.py`.

## Whole chapters and entries

Whole chapters need a backend at internal contract 1.42.0; without it a draft works as before. No pipeline version or
index recipe changes.

A book gives some things over several pages, and a draft's searches find only some of those pages. A procedure: a
monk's sheet had neither the page that turns ability scores into modifiers nor the one on health at first level, so it
left its five modifiers and its health blank (NEW-S5, QA of 2026-12-15). An entry: after that was fixed, a wizard's
sheet still lacked the table of what every wizard starts with (saves, skills, gear, spell slots), and a level 5
cleric's lost its subclass's level 5 spells (tenth rerun). `retrieval/chapters.py` and `search.best_seed`,
`search.entry_seeds` and `search.with_chapters` read them whole, for a draft of an area that names a chapter query
([the chapter of a character](conversation-jobs.md#the-chapter-of-a-character)):

- **The chapter query's seed** (`search.best_seed`, `chapter_seed`). The chapter query is ranked like a further pass
  (`rank_tiers`, 4 a tier, the tiers compared). Of each tier's first indexed passage that is not far from the query,
  the one most like it is the seed. A campaign's history book has a first passage for any query, so the tier order
  alone would read its chapter. With one tier its first passage is the seed; with several that could not be compared,
  or none found, there is none (`retrieval.chapter_none`). A failed search of the chapter query is logged as a further
  pass's failure, and the entries are still read.
- **The entries' seeds** (`search.entry_seeds`). Each name of the plan that is the very title of an entry the sources
  hold parts of (`lanes.pointers.entries`, the rule of the search for an entry's opening: "Classes > Wizard" for the
  name "Wizard"), at most 3 (`draft.LEADS`), in the order of the plan's names. The seed is the first passage held of
  that entry. Its chapter is the whole entry when the entry fits the backend's limit, as every class of the SRD does
  (6,000 to 27,000 code points), and more when the part of the book that holds it fits too. A name that is the title of
  no entry (a background with no part below its own text) has none.
- **The chapters.** One call to `POST …/passages/chapters` (`JobsApi.passage_chapters`) with the seeds, at most 4
  (`MOST_CHAPTERS`, the backend's limit). The backend answers each one's chapter: the neighbours under the largest
  section path around it that holds at most 40,000 code points, the rule of the sections with a larger limit. The
  worker works out no chapter itself.
- **What is added.** Chapter after chapter (the query's, then the entries' in order), the pieces the sources do not hold
  and that no earlier chapter gave, by id or by text in the same tier, in reading order, after the passages of their
  tier. Each chapter's pieces all or none, within 72,000 code points for all of them (`CHAPTER_BUDGET`); one that does
  not fit is left out and a later, smaller one may still fit. Every piece is an ordinary handed passage, cited as any
  other.
- **Last.** The chapters are read after every other search of the draft, so they change none of the passes that what
  was found leads to (a class's choices, the entries it points to). They only add.
- **Optional.** The call is waited for 2 s at most (`CHAPTER_BUDGET_SECONDS`). A 404 (a backend before 1.42.0), a
  refusal, a failure, an answer out of the contract or a timeout adds nothing, with one line
  `retrieval.chapter_unavailable` (`tiers`, `reason`, `status`, `chapterSeconds`). `MINIMUM_BACKEND_CONTRACT_VERSION`
  stays 1.41.0; the backend and this worker may be deployed in either order.
- `retrieval.chapter_done` carries the seeds' `tiers` and counts only: `chapterPassages` (the passages of every chapter
  answered), `chapters` (those that added a piece), `added`, `addedText` (code points), `leftOut` (chapters) and
  `chapterSeconds`.
- Tests: `tests/test_chapters.py`; the chapter query is recorded like the others (`tests/retrieval_fixtures.inputs`).

## A further pass compares the tiers

Each tier ranks its own passages, and a fused score only says a rank, so a book that holds nothing on a query has a first
passage too. Beside a rulebook, a history book of the campaign gave about 80 of the 245 passages of a character sheet, and
next to none was cited (QA of 2026-12-14). So a further pass that takes passages on their rank (`search.find_guidance`: a
guidance query, a planned query) asks Qdrant once more per tier for the cosine similarity of the passages it found
(`PassageStore.similarities`), which does compare, and keeps on rank only those with at least half the similarity of the
best of every tier (`NEAR_SHARE`).

- **Still kept, however far:** what the pass looks for with its condition (`Deeper.fits`: a name, a table), a passage
  still being indexed, which has no vector yet, and everything when only one tier has sources or the comparison fails
  (`retrieval.near_unavailable`).
- **Not compared:** the request's own search (`find_sources`), and the passes that take nothing on rank (a name, a
  pointer, a table's titles).
- **A similarity, not a place among the nearest.** Places run out: with the 24 nearest of every tier, 5 of 8 house rules
  were left beside a rulebook uploaded twice. A share of the best similarity does not count copies.
- Tried on the SRD beside Portuguese history books (2026-12-14), first 4 passages of each tier. On the 36 queries it was
  chosen with: 88 of 88 of the rulebook's kept, 9 of 88 of the unrelated book's, 8 of 8 house rules. On 32 others: 54 of
  64, 6 of 64 and 8 of 8; the 10 lost were all matches on a lone letter. From a share of 0.55 house rules began to go.
  Another embedding model needs the share tried again.
- `retrieval.guidance_done` carries `far`, the count of found passages left out that way, and `nearSeconds`.
- Tests: `tests/test_search.py`.

## Reading passages by id

The route exists from backend contract 1.8.0.

`contracts/internal.json` carries
`POST /internal/v1/jobs/{jobId}/claims/{claimId}/passages` (`readJobPassages`): with the claim's `X-Job-Grant` and
`{ids}` (1 to 100 passage ids), the backend answers `{passages: [{id, tier, text, sectionPath, page}]}` in the order
asked, each id once, `tier` being `campaign`, `system` or (from backend contract 1.13.0) `other`. It checks every id against the job's resolved scope before
decrypting anything. The refusals: 400 `request.invalid` for a malformed body or an id that is not a UUID (before
the grant); 403 `job.grant_refused` for a wrong, ended or lapsed grant; 400 `job.passages_invalid` for no id, more
than 100 or a null one; 403 `job.passages_refused` for a kind that reads no passage; 404 `request.not_found` when the
job's campaign is gone; 403 `scope.passage_refused`, naming no id, when any id is out of the scope. The worker calls
it through `JobsApi.passages`, which raised `MINIMUM_BACKEND_CONTRACT_VERSION` to 1.8.0.

From backend contract 1.39.0, `POST …/passages/sections` (`readJobPassageSections`, `JobsApi.passage_sections`) takes
the same `{ids}` under the same checks and refusals, and answers `{sections: [{id, passages: [...]}]}`: one entry per
id, in the order asked, `passages` being the section the id belongs to, in reading order, its own passage included
([Different passages and whole sections](#different-passages-and-whole-sections)).

From backend contract 1.42.0, `POST …/passages/chapters` (`readJobPassageChapters`, `JobsApi.passage_chapters`) takes
1 to 4 ids under the same checks and refusals (400 `job.passages_invalid` for more), and answers
`{chapters: [{id, passages: [...]}]}` the same way, each entry the id's chapter
([Whole chapters and entries](#whole-chapters-and-entries)).

## The other tier

The `other` tier needs a backend at contract 1.13.0.

A question input lists three tiers, in order: campaign,
system and `other` (the GM's other campaigns' and systems' materials, when the GM switched that tier on; empty
lists otherwise). `retrieval.search.TIERS` is `("campaign", "system", "other")`: an `other` tier is searched like the
others, its pending pages take their turn after the system tier's, and its passages are handed over labelled
`other`. The backend works out every tier and every material switch; the worker never does. An input with an
unknown tier, or tiers out of that order, is still `retrieval.input_invalid`. It raised
`MINIMUM_BACKEND_CONTRACT_VERSION` to 1.13.0. Deploy order: the backend first (a 1.12 worker refuses its question inputs, which now always list
the `other` tier, so questions fail with `retrieval.input_invalid` until this worker is deployed), then this worker.

## Resolving the system's terms

Term resolution needs a backend at internal contract 1.23.0; it changes neither the pipeline version nor the index
recipe.

An answer asks the backend to resolve its question's terms (`POST …/terms`, `JobsApi.terms`, no body: the
backend matches the turn's question against the system's ontology and the scope's record names), alongside the
question's embedding (`search.TermResolver`, `rank_tiers`), and waits at most `search.TERMS_BUDGET_SECONDS` (1 s)
from the ask. It answers `{recordTypes, names, records}`: the names join the keyword query only; each tier's records
search gets one more Qdrant query of the resolved types the scope has, fused with it by RRF (`merge_records`); and
the resolved records come first among the records read, of whatever tier the backend labels, then the records
search's, at most `search.RESOLVED_LIMIT` (12) in all, so the prompt holds no more record blocks than before. An empty answer, a 404 (a backend before 1.23.0), any failure, an answer out of the contract or a
timeout leaves the search exactly as before, with `answer.terms_unavailable` (`reason`, `status`); a records read
refused with resolved records in it is read again without them. The backend resolves the turn's own question, also
when the search reads its standalone query: the route has no body, so the rewrite never reaches it. The answer never fails because of term resolution,
the worker derives no definition or type from the names, and no name reaches a prompt or a line
(`retrieval.terms_resolved` and `retrieval.search_done` carry counts, `termsSeconds` (the term call's own
duration, the budget when it is late), `resolvedRecords` (those actually handed) and `resolvedLeftOut`). The library search resolves nothing. `MINIMUM_BACKEND_CONTRACT_VERSION` stays 1.20.0; deploy the
backend first, then this worker. The fixed pairs (`tests/fixtures/retrieval/questions.json`, `termPairs`, recorded
with `tools/record_embeddings.py`) prove each Portuguese term finds its English record first among the records.

## Library search

The job kind is `library.search`. It came with backend contract 1.15.0 and did not change the internal contract.

`lanes/search.py` `SearchJob`, registered in every mode, runs a GM's search over the campaign's scope only and calls
no model. Its claim input is the backend's search input (`Scopes.searchInput`): the question input's shape with
`query` (1 to 500 code points, `search.MAX_QUERY`) in place of `question`, read by
`search.question_input(raw, field="query")`; the backend has already narrowed its tiers by the search's tier and
material filters, and the worker never works out a tier.

- Each tier with sources is searched as a question's is (`search.rank_tiers`, shared with `find_passages`: the
  query embedded under the query prompt, Qdrant's dense and sparse prefetches fused by RRF under the owner and
  source filters, and the tier's pending passages read and ranked by the query's tokens), but with up to 20
  candidates per tier (`LIMIT`), each with its fused score (`search.fused`).
- The tiers are merged by that score, highest first; a tie keeps tier order (campaign, system, other), then each
  tier's own order (`merge`).
- The candidates' text is read through the backend in calls of at most 100 ids (`read_texts`, each call checked as
  `search.read_passages` checks a question's).
- Every candidate whose text, folded (`keywords.fold`: NFKC, casefold, accents dropped) with its runs of white space
  made one space, contains the query folded the same way moves to the front, in its existing order
  (`exact_first`): a passage holding the query verbatim, whatever its case or accents, comes first.
- The result is the first 20 ids, `{"ids": [...]}`; the backend re-checks every one against the scope and refuses
  the whole result for one outside it. The index's payload, its vectors, the keyword numbering and `INDEX_RECIPE`
  are unchanged.
- Failures as `find_passages`: `retrieval.input_invalid` (also for a question input, or a query past 500 code
  points) and a refusal of the passages route with its code, with `retry: false`; Ollama, Qdrant and the passages
  route down are retryable. Lines (`retrieval.library_search_started`, `retrieval.library_search_done` with the
  tiers, candidate, exact-match and pending counts, the ids and the timings including `rerankSeconds`,
  `retrieval.library_search_failed`) never carry the query, a text or the key.
- Tests (`tests/test_search.py`, "the library search") use the recorded fixtures; the two search queries
  (`searches` in `tests/fixtures/retrieval/questions.json`: "to Fire damage", an exact phrase of Frost Brand that two
  passages about fire outrank by meaning, and "Fire damage", held by three passages) were recorded through the
  Ollama tunnel and appended to `vectors.json` (`record_embeddings.py --check` passes on all 39 inputs).
- Deploy order: the backend (it adds the job kind), then this worker, then the frontend, which creates the first
  search.

### Records in the library search

Records in the search need a backend at internal contract 1.18.0. The library search also answers record points
(`store.EVERYTHING`: no condition on `record_type`), mixed with passages by their fused score; Qdrant returns only
each point's `record_type` (`with_payload` limited to it), which tells a record from a passage. A search input may
carry `recordType`, a record type key (`indexing.RECORD_TYPE_KEY`; anything else, or `recordType` in a
question input, is `retrieval.input_invalid`): then the filter is `record_type == key` (`store.records_of`), no
passage is found and no pending passage is read. Only passage candidates have their text read; `exact_first`
moves the passages holding the query to the front and leaves every record at its fused rank among the rest (the
backend, which holds names, puts a record whose name equals the query first). A record still being indexed has no
point, so it is not found (records have no keyword fallback). The result stays `{"ids": [...]}`, passages and
records alike, and `retrieval.library_search_done` adds the count of records among the ids. A question's passages
search (`find_passages`) is unchanged: passages only. This raised `MINIMUM_BACKEND_CONTRACT_VERSION` to 1.18.0: an older
backend would refuse a result that names a record. Deploy order: the backend, then this worker, then the frontend.

### Records in answers

Records in answers need a backend at internal contract 1.19.0. `search.find_sources` with a record
reader (only `question.answer` passes one; `find_passages`, the `test.question` probe and the library search do
not) runs, per tier and with the same vectors, the passages search exactly as before and then one records-only
query (`store.RECORDS`: `must_not record_type is empty`, `search.RECORD_LIMIT` = 4 points, `record_type` read
back), so passages keep their 8 slots and their ranking. The record ids found, in tier order, are read in one call
to `POST …/records` (`JobsApi.records`: `{id, tier, type, name, fields, page, sectionPath}`, checked in the order
and the tier asked, as passages are), never sent to `…/passages`; a refusal fails the answer with its code and no
retry (`retrieval.records_refused` when it names none), a route down is `retrieval.records_unavailable`,
retryable. `retrieval.search_done` keeps `ids` (the passages) and adds `records` (the record ids; `[]` when none).
This raised `MINIMUM_BACKEND_CONTRACT_VERSION` to 1.19.0.
