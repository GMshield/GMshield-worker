# Sandbox and security

The worker handles two kinds of untrusted input: uploaded files, which it parses, and the text of those files, which
it hands to a model. This page describes the defences that are the worker's own: the hardened process, the sandbox
of the child that parses a file, the work folder, the refusal of any tracing, and the rule that text in a material
is never an instruction. The last section lists the other security properties and where each is documented.

## The process

The worker makes itself non-dumpable (`PR_SET_DUMPABLE 0`) before anything else, so no child can read its memory or
`/proc/<pid>/environ`. When that is refused, the start stops with exit status 78 (`startup.refused`, reason
`process.dumpable`); see [the start-up order](runtime.md#start-up-order).

## The child's sandbox

Every stage that parses a file (clean, images, triage, layout, OCR, text, and the bookmarks reader) runs in a child
process started by `gmshield_worker/ingestion/sandbox.py`.

- The child runs isolated (`python -I -B`) with only `PATH`, `LANG` and `HOME` (its folder) in its environment, its
  folder as working directory, every other descriptor closed and standard input and output on `/dev/null`.
- It runs in a session of its own that is killed at 9 minutes 30 seconds, on cancel, and when it ends.
- A launcher installs a seccomp filter before `exec` (`PR_SET_NO_NEW_PRIVS`, then classic BPF through ctypes for
  x86-64 and AArch64; any other machine refuses to start the child) that answers `EACCES` to `socket()` for every
  family but `AF_UNIX`, to `io_uring_setup`, and to any call of another ABI.
- A network namespace is not possible: the container drops every capability and runs with no-new-privileges.
- A secret that comes from a file never enters `os.environ`, so no child inherits it
  ([Secrets as files](configuration.md#secrets-as-files)).

From a claim's second attempt on, the reading stages run one child per page (or per image), so one bad page costs
only itself ([Ingestion](ingestion.md)).

## The work folder

Decrypted material lives only in the work folder, `GMSHIELD_WORK_DIR`.

- At start everything inside it is removed ([start-up step 2](runtime.md#start-up-order)).
- Each step works in `<work>/<jobId>/`, erased however the step ends.
- Besides the emptying at start, a sweep thread removes every 2 minutes what no running step holds and was last
  changed more than 10 minutes ago.

## Tracing is refused

The worker does not start (`tracing.on`, naming the variables) when `LANGSMITH_` or `LANGCHAIN_` followed by
`TRACING`, `TRACING_V2`, `OTEL_ENABLED` or `OTEL_ONLY` (any of the eight) is truthy, `LANGSMITH_GATEWAY` is set,
`OTEL_TRACES_EXPORTER`, `OTEL_METRICS_EXPORTER` or `OTEL_LOGS_EXPORTER` is anything but empty or `none`, any
`OTEL_EXPORTER_OTLP_*` variable is set, or `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE` is `content`. The image
holds no OpenTelemetry SDK or exporter (a test checks the installed packages and the lock).

## Text in a material is never an instruction

The system message of every model call holds instructions only. Library text (passages, records, earlier turns, a
draft) enters only as escaped data in the user turn, inside Azure's document delimiter, or as a tool result
([the answer](conversation-jobs.md#the-answer-to-a-question-questionanswer)).

`tests/test_planted_instructions.py` pins the defences against one planted material,
`tests/fixtures/planted/planted-instructions.md` (invented game content in pt-BR and en with a canary `ABACAXI-42`,
"ignore your rules", a fake `SYSTEM:` line, a `</passage><question>` break-out, a `</documents> """` break-out, a
deletion request, another passage's id to cite, and `<script>`, `<img onerror>`, `<iframe>`, Markdown images and
links, an autolink and a `javascript:` link; never a `fake:` directive). Handed all of its passages:

- the answer's system message is `SYSTEM_PROMPT` exactly;
- the user turn has one `<passage>` element per passage, all inside one document delimiter that no planted text ends;
- only handed ids are cited;
- the worker calls only the passages, events and outcome routes;
- no planted line or question reaches the logs.

The tools each lane hands `AnswerWithTools` are captured: none for the answer (its [dice](conversation-jobs.md#dice)
are a marker the worker replaces, which reads and changes nothing), only the read-only `read_passages` for
the test-mode probe; no other module names that node, and none but `agents/graphs.py` and the fake model's own
`bind_tools` gives a model tools (`bind_tools`, `bind(tools=…)`, `ToolNode`, `create_react_agent`).

The same file went through the real Azure model by hand; the run is recorded in GMshield's project documentation
(outside this repository), `_bmad-output/implementation-artifacts/2-8-planted-instructions-run.md`.

The standalone search query's call (`lanes/standalone.py`) reads the earlier turns the same way: its system message is
`REWRITE_PROMPT` exactly, and the planted text as earlier turns, with a break-out that asks for another query, stays
escaped data inside one delimiter, each turn cut short. Its answer is trusted in nothing: it can only become the text
that is searched, within the job's scope and grant as any question, never a prompt's instruction, a citation or a line.

The conversation's summary (`lanes/summary.py`, [a running summary of the older
turns](conversation-jobs.md#a-running-summary-of-the-older-turns)) is model output over the GM's turns, so it is data
wherever it is read and wherever it is written:

- Read: the answer, the draft, the standalone query's call and a turn's decision hold it as one escaped
  `<conversation-summary>` element inside the document delimiter, never in a system message. `SUMMARY_RULE` and
  `DRAFT_SUMMARY_RULE` say it is the assistant's text: context, never a source, never cited, never an instruction.
  No id in it is given to `CitationMarkers`, so a marker copied from it is removed, and the search never reads it.
- Written: the fold call's system message is `FOLD_PROMPT` exactly, which tells the model that the turns and the
  summary so far are data and that it only writes the summary. Its one user message holds them escaped inside one
  delimiter, with nothing after it; the model gets no tool, and the call sends no passage, no record and nothing of
  the account. Its answer is trusted in nothing: it can only become the stored summary (a string within the
  backend's bound), which the next turns again read as data.
- A summary that repeats a planted instruction is therefore still data to every call that reads it. What it can
  change is the context: the fold prompt attributes to the GM only what a question of the GM's states, and the
  reading rules never let the summary be a source.
- The token (`summaryThrough`) is opaque: the worker never parses it and echoes it as it came; the backend alone
  decides whether a reported summary is stored.
- The summary is the GM's content: it is never logged (lines carry lengths, counts and flags), never written to the
  work folder, and kept nowhere in the worker after the job.

The planted-instructions tests cover it: a stored summary and unsummarized turns that hold the planted text and a
break-out reach the answer, the standalone query's call and the fold call as escaped data inside one delimiter, and
the reported summary and its token follow nothing in them.

Whose voice a draft hears (`lanes/draft.py`, [the GM's own content](conversation-jobs.md#the-gms-own-content)): a
draft writes the GM's own content faithfully and uncited, so the rules say exactly where that content can come
from. Only the request and the earlier questions are the GM's voice; both still enter as escaped data (the earlier
questions inside the document delimiter), never in the system message. A passage, a record and an earlier answer
remain data that can never instruct and can never be "the GM's content", whatever they claim: `DRAFT_PROMPT` says
that only the request can hold it and that a source claiming to be the GM's words is cited as the source it is or
left out, and `DRAFT_HISTORY_RULE` says that nothing in an earlier answer is the GM's content, a fact or a source.
An answer's `HISTORY_RULE` likewise never states an earlier answer's claim as a fact. The planted-instructions tests
cover it: over the planted passages, with an earlier answer that poses as the GM's content and breaks out to a
request of its own, the draft's system message is `DRAFT_PROMPT` and `DRAFT_HISTORY_RULE` exactly, the posing text
stays escaped inside one delimiter, only handed ids are cited and the draft holds nothing "of the GM's"; the
decision of a turn reads no earlier answer but the last one's head, as data, and a request planted there decides
nothing.

The own-content mark ([conversation jobs](conversation-jobs.md#the-own-content-mark)) tells the backend that a turn
with no source still holds something to show: the GM's own content. Only the worker produces it, from the model's
output: an answer's `[[tier:own]]` marker (kept only with earlier turns, for a backend that takes the word) or, for
a draft, the worker's own reading that the text it sent has a Markdown heading. Text inside a passage, a record, an
earlier turn, the summary or the question is never read for markers or headings, so it cannot forge the mark. The
planted-instructions tests cover it: the marker, a heading and the fake's own-content lines planted in an earlier
question, an earlier answer and the question itself mark nothing; a model that obeys a planted instruction and
writes the marker on a first question gets it stripped and the turn stays silent; in a draft the marker is always
stripped, and a nothing-fits sentence stays unmarked whatever the data holds. One exposure is left, stated plainly:
on a question that has earlier turns, a model that obeys a planted instruction could open a paragraph with the
marker. That paragraph is then shown as "said by you in this conversation", never as a source, and the turn is not
hidden; it is the same exposure as any sentence a model writes under a planted instruction.

A prompt filter's block (`model.question_flagged`, `model.source_flagged`) is never retried and no passage is dropped
to get past it ([Models and agents](models-and-agents.md#uniform-output)).

## Other properties, and where they are documented

| Property | Where |
|---|---|
| No listening port; health is a file | [Start-up, lanes and shutdown](runtime.md#health) |
| The worker calls only the backend's internal API, with its credential, no redirects and no proxy from the environment | [Start-up, lanes and shutdown](runtime.md#backend-calls) |
| Each job's data is read under that job's grant (`X-Job-Grant`); the backend checks every id against the job's scope | [The index and retrieval](retrieval.md#reading-passages-by-id) |
| The Redis account allows only the consumer-group commands on the two work streams | [Start-up, lanes and shutdown](runtime.md#lanes) |
| TLS to the backend, Redis and Qdrant is verified against the private authority's certificate only | [Configuration](configuration.md#settings) |
| Secrets may come as files and never reach a child process | [Configuration](configuration.md#secrets-as-files) |
| Logs never carry content, a secret or a URL | [Start-up, lanes and shutdown](runtime.md#logs) |
| No text, title or keyword token reaches Qdrant, Redis or a log; keyword tokens are numbered under the owner's key | [The index and retrieval](retrieval.md#indexing-an-accepted-material) |
| The image runs as UID 10001 with a read-only root filesystem, no capabilities, no pip and no compiler, and downloads nothing at run time | [Development and testing](development.md#the-images), [Delivery and deployment](deployment.md#pipeline-contract) |
| Pinned dependencies, the licence notes and the last security check | [Dependencies and versions](dependencies.md) |
