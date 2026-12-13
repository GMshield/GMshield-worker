# Ingestion

The `ingestion` job kind turns an uploaded material (a PDF, a TXT or Markdown file, or a set of photos) into cleaned
files, page texts, page views, passages and records. The backend drives the chain: each job is one step, and a step's
report names the next steps. This page describes every stage, its limits and its failure codes. The code is in
`gmshield_worker/ingestion/`; every stage that parses a file runs in a sandboxed child process
([Sandbox and security](security.md#the-childs-sandbox)).

## The chain and its pipeline version

| Stage | Module | Input | What it does |
|---|---|---|---|
| `clean` | `clean.py` (pikepdf) | a PDF | removes active content, saves without encryption, splits into batches of 20 pages |
| `images` | `images.py` (Pillow, pi-heif, pikepdf) | a set of photos | decodes each photo and assembles one PDF, then as `clean` |
| `text` | `text.py` (standard library) | TXT or Markdown | decodes and cuts into pages of at most 3,000 code points |
| `triage` | `triage.py` (pypdfium2) | a batch | decides per page: text layer or image |
| `layout` | `layout.py` (Docling) | a run of text pages | reads lines and blocks in reading order, renders the page pictures |
| `ocr` | `ocr.py` (OpenCV, Docling, Tesseract) | a run of image pages | straightens and reads each page |
| `passages` | `passages.py` (in-process) | every text file of the version | cuts passages and builds the outline |
| `records` | `records.py` (a model call) | the passages of 10 pages | extracts records and proposes record types and terms |

`PIPELINE_VERSION` (`gmshield_worker/ingestion/__init__.py`) is "10". Every report carries it, and a step whose claim
input names another version fails with `ingestion.pipeline_changed` (`retry: false`), so the backend restarts the
chain. What each version added:

| `PIPELINE_VERSION` | Added | Backend internal contract |
|---|---|---|
| "3" | reading pages: triage, layout, text and OCR | |
| "4" | the passages stage | 1.4.0 or later |
| "5" | page views | 1.5.0 or later |
| "6" | photos as the pages of one material | 1.6.0 or later |
| "7" | bookmarks in section paths and smaller passages | |
| "8" | the records stage | 1.17.0 |
| "9" | proposals of record types and terms | 1.20.0 |
| "10" | a picture block without text holds the lines that lie in it (a monster's box of statistics), and a bookmark opens its section at a picture or table that starts with its title | - |

Approved record types came with backend internal contract 1.21.0 and no pipeline bump.

## Ingestion steps and the clean stage

The `ingestion` handler runs one step of a version's chain, dispatched on
its stage (`step.py`). The `clean` stage is a PDF's first step. In `<work>/<jobId>/` (erased however the step ends) it
streams the step's input (`GET …/claims/{claimId}/inputs/source`, 8 MiB chunks, its own timeouts:
2 s to connect, 60 s per read), runs `ingestion/clean.py` in the sandbox, streams the cleaned
original and every batch of 20 pages back (`POST …/outputs`, each checked against the answer's
size and SHA-256) and reports `{pipelineVersion, pageTotal, original, batches, next: []}`. A PDF
that needs a user password fails with `ingestion.password_required` and one qpdf cannot read with
`ingestion.file_unreadable`, both with `retry: false`; a crash, the deadline or a failed transfer
is `ingestion.step_failed`, which the backend retries while attempts remain.

- The clean stage removes JavaScript, embedded and attached files, `OpenAction` and every `AA`,
  every action other than GoTo and URI, XFA, and RichMedia, Movie, Sound, Screen, 3D and file
  attachment annotations, and saves without encryption (an owner password is dropped). A batch
  holds nothing of the other pages.
- The child runs in the sandbox described in [Sandbox and security](security.md#the-childs-sandbox); the work
  folder's rules are there too.
- Logs carry the job's trace id, the sizes, counts and times, and the child's and the worker's
  peak RSS (`childMaxRssKib`, `workerMaxRssKib`). A generated 1 GiB PDF is cleaned with a child
  peak under 512 MiB (`tests/test_clean.py`).

## Reading pages: triage, layout, text and OCR

The clean report asks one `triage` step per
batch. Triage (`triage.py`, pypdfium2) gives each page a layer: `text` when its text layer has at
least 16 characters other than whitespace, unless it has fewer than 200 and one image covers at least
half of the page, else `image`; its report gives the `layers`, one `layout` step per run of text pages,
then one `ocr` step per run of image pages, cut to at most `OCR_PAGES` (10). Layout (`layout.py`)
reads the run with Docling 2.145.0 (`do_ocr=False`, table structure on; the models' folder and 2
threads on the command line, since the child's environment is empty) and sends one JSON file of
its pages back as `texts`, each page `read_directly`: the page's lines (text and box) and its
blocks in reading order (label, text, box, heading level, table rows), boxes as fractions from the
top-left corner. A TXT or Markdown upload gets one `text` step (`text.py`): decoded as it streams
(UTF-8 without its BOM, else cp1252) and cut into pages of at most 3,000 code points at Markdown
headings, then blank lines, line ends and whitespace, each with its heading path and code-point
range; the file goes back unchanged as the `original`, with one `texts` file per 500 pages.

- OCR (`ocr.py`) renders each image page at 216 DPI (smaller when its longer side would
  pass 10,000 pixels), turns it upright with Tesseract's orientation detection (`--psm 0 -l osd`),
  checked by reading (the detection was half a turn wrong on every page of an 1892 scan): Tesseract
  reads a band across the middle of the page as detected and half a turn further, and half a turn further wins
  only when it reads at least 10 more words at 60 or more confidence (about 1 s more per page on roberto-server;
  Docling's own detection is switched off, since the page reaches it upright),
  straightens a skew within ±20° with OpenCV (from 0.5°, white fill), and reads it with Docling and
  Tesseract (`por`+`eng`, full page, tables and heading levels) into layout's page shape, its lines
  being Tesseract's words. Each page is `read_by_ocr`, or `unreadable` when OCR finds fewer than 16
  characters other than whitespace (a blank scan); the pages read go back as `texts`.
- A step whose claim input names another `pipelineVersion` fails before any download with
  `ingestion.pipeline_changed` and `retry: false`; the backend restarts the chain.
- From the claim's second attempt on, triage, layout and OCR run one child per page, each with 540 s
  divided by the step's pages; a page whose child fails, crashes or runs out of time is reported
  `unreadable`.

## Passages

The passages stage needs a backend at contract 1.4.0 or later.

The clean report and the text
report end their `next` with `{"stage": "passages", "firstPage": 1, "lastPage": <pageTotal>, "input": "texts"}`:
a step over every text file of the version, which the backend holds with no job until every page has an outcome.
Its claim input names those files in page order (`texts: [{name: "text-<fileId>", firstPage, lastPage}]`). The
stage cuts in-process (it reads only our own JSON): it downloads one text file at a time
(`GET …/inputs/text-<fileId>`) and feeds its page records to `passages.py`, which carries the section across files
(a PDF's bookmarks come first; see [Bookmarks and passage size](#bookmarks-and-passage-size)).

- PDF records: blocks in reading order; a heading block (`headingLevel` set) closes the open sections at its level
  or deeper and opens its own; the section path is the open headings, outermost first, and every heading with text
  is an outline entry `{level, title, page}`. Text records: `headingPath` is the section path, and each heading a
  page newly enters is an outline entry whose level is its depth. `page_header` and `page_footer` blocks, and
  blocks with no text, never enter a passage.
- Cutting at 3,000 code points (the text stage's page limit): a new passage starts at a new section, at a new page
  (a passage lies on one page) or when the next block would pass the limit. A passage that does not open its
  section starts with its leaf heading, so each part of a long stat block repeats it. A table (rows one per line,
  cells joined by ` | `) stays whole while it fits; a longer one is cut between rows, each part starting with the
  heading and the first row. Any other block over the limit is cut as `text.py` cuts; a text page at its blank
  lines.
- The report gives `passages: [{page, sectionPath, text, boxes | range}]` in reading order (`boxes`: the blocks'
  boxes on the page; `range`: `[start, end)` in code points of the page's text) and `outline`. The backend mints
  the passage ids and stores both encrypted; a version with no text file (every page unreadable) reports none.

### Text in a box taken for a picture

The layout model takes a tinted box of text for a `picture`, and gives it no text. The SRD 5.2.1 prints each monster's
armor class, hit points, speed and abilities in such a box, and a block without text enters no passage, so those lines
were read and could not be found. From pipeline "10", `layout.fill_pictures` gives a picture block without text the
page's lines whose centre lies in it and in no block with text: pieces of one row joined by a space, the rows in reading
order, and a line in several pictures goes to the smallest (a page's background picture takes nothing from a box on it).
A box whose lines do not read as text (fewer than three words of two letters, or mostly marks) stays without text, so a
scan's noise in a drawing adds nothing; a map with printed labels gets them as text. The same step serves scans (`ocr.py` uses `page_records`).

Measured on the whole SRD 5.2.1 with the real layout model (2026-12-13): armor class and hit points searchable under the
right monster for 83 of 328 monsters before, 325 after. A book read by an older pipeline keeps its gap until it is
reprocessed.

### Bookmarks and passage size

These rules hold since `PIPELINE_VERSION` "7" (the retrieval-quality fix). It reaches new uploads only: an accepted version
keeps the passages and paths pipeline "6" gave it (AD-15) until its material is uploaded again. Docling ranks
heading styles per batch and per page retry, so its levels no longer nest headings. When the claim input of a PDF's passages step names the version's
cleaned original (`original: "original"`; backends that serve it to a `texts` step), the step downloads it and
runs `clean.py bookmarks` in the sandbox, which writes the outline as `[{title, depth, page}]` (depth from 0, page
from 1; named destinations resolved; an entry whose page does not resolve, or with no title, dropped and its
children lifted; the document-title root dropped when it is the only entry at depth 0). The original is deleted
before the text files come; a child that fails leaves no bookmarks (`ingestion.bookmarks_unread`), and the paths
then come from the headings alone. A PDF passage's section path is the path of the last bookmark entered, plus
the last Docling heading after it: every heading replaces the one before it, and a heading whose title is already
in the path (the current heading, or any bookmark's title; compared after NFKC, casefold, and punctuation and
whitespace as one space) is read as an ordinary block. A bookmark is entered on its page just before the first
block that carries its title (a heading first; a title the block holds twice counts as one), else before the first
picture or table that opens with its title, else with the next bookmark of its page that matches, else at
the page's start (none of the page's matches) or end. The outline lists every bookmark (level: its depth from 1)
and every heading kept (one level under its bookmark path). A new passage starts at every bookmark and heading;
blocks join a passage only while it stays within `PASSAGE_TARGET` (1,200 code points), except the passage that
opens its section, which joins up to the 3,000 limit (a stat block stays whole); a single larger block is a
passage of its own. Text pages join their paragraphs by the same rule. Tables keep their rules.

## Page views

Page views need a backend at contract 1.5.0 or later; deploy the backend before the worker.

Every page a reading child
reads gets a page view in its step's report, `pageViews: [{page, picture: {fileId, width, height}, lines: [{text,
box}]}]`, or for a text page `{page, text}`. A page whose child fails, crashes or times out gets none.

- `layout.py` renders each page it read with pypdfium2, after Docling, at the scale whose longer side is 2,000
  pixels (never above the OCR stage's 3.0), and writes it as WebP of quality 80 (`page-NNNNNNN.webp`, listed with its
  size in the manifest's `pictures`). `ocr.py` keeps the straightened picture it hands to Docling, shrunk the same
  way, so its boxes (fractions of that picture) still lie over its lines; a blank scan reported `unreadable` keeps
  its picture with no lines.
- The parent checks each listed picture (pages asked for, each once, a plain file of its own, 1 to 10,000 pixels a
  side), sends it back as an output, and takes the page's lines from its record: those with text and a box of four
  fractions, each cut to 4,096 code points, at most 10,000. The text stage gives each page's text from its own
  `texts` files (at most 16,384 code points).
- The backend stores one encrypted page view per page and adopts each picture as a `picture` file of its page; a
  report replaces the views of the pages it carries. Deploy the backend before this worker.

## Photos as the pages of one material

Photos need a backend at contract 1.6.0 or later.

An
image set's version has the format `images` (an image sent alone is a set of one). Its first step, `images`, has the
claim input `input: "images"` and `inputs: [{name: "image-<uploadId>", format}]`, the set's images in their
confirmed order, each downloaded by its name (`GET …/inputs/image-<uploadId>`).

- `images.py` decodes each with Pillow (HEIC through pi-heif, no system libheif), turns it upright by its EXIF
  orientation, lays a transparent one on white, keeps it grey or makes it RGB, shrinks it (never enlarges) to at most
  24 million pixels and 10,000 a side, and writes it as a JPEG (quality 90, which also drops the photo's other
  metadata) on a page of its pixels at 216 DPI, the OCR stage's resolution. A multi-frame TIFF gives one page per
  frame, in place. A picture past 200 million pixels is refused before it is decoded. An image or a frame that does
  not decode is a blank A4 page at its place; it never fails the step.
- The child writes what `clean.py` writes (`original.pdf`, batches of 20 pages, the manifest) plus `unreadable`,
  the blank pages (logged as `undecodedPages`). The report is clean's: `original`, `batches`, one `triage` step per
  batch and the held `passages` step. Triage, layout, OCR and passages then read the pages as a PDF's (format
  `images`); OCR reports a blank page `unreadable`, as any blank scan, so Reprocessar finds the step that read it.
  The backend removes every image's raw upload once the original is recorded.
- From the claim's second attempt on, one child decodes each image (`--decode`, a share of the 540 s each) and a
  last one assembles (`--assemble`): an image whose child crashes or runs out of time is one unreadable page.
- A restart (`ingestion.pipeline_changed`) or a retry from the stored original gives the `images` step
  `input: "source"`, the assembled PDF, which is cleaned and split again as `clean` does.
- The in-image check decodes `tests/image/two-colours.heic` (provenance in `tests/image/test_image.py`) in the
  sandbox and reads two photographed pages, one of them lying on its side with its EXIF orientation, by OCR.

## Records: rules, spells and items

The records stage needs a backend at internal contract 1.17.0. The
passages step's report also asks one `records` step per run of `RECORDS_PAGES` (10) pages that holds a passage:
`{stage: "records", firstPage, lastPage, input: "passages"}` (`step.records_steps`). The backend mints the passages'
ids, so a records step can only follow them.

- A records step's claim input names `input: "passages"` and `recordTypes` (the core keys `rule`, `spell`, `item`),
  and its claim carries the `model` (only a records step calls one). It downloads `passages`, the JSON Lines
  `{id, page, sectionPath, text}` of its pages, checked (`records.read_passages`: an id of its own each, a page of the
  run, the backend's limits); a malformed input or `recordTypes` fails with `ingestion.step_failed` and
  `retry: false`.
- One structured call (`models.structured.structured_call`, `chat_model` with `RECORDS_TIMEOUT_SECONDS` 480 and
  `RECORDS_MAX_TOKENS` 16,000; no streaming): Chat Completions (Azure OpenAI, OpenAI) through strict structured
  outputs (`method="json_schema"`), any other model through a forced tool call. The prompt follows the rule that text in a material is never an
  instruction ([Sandbox and security](security.md#text-in-a-material-is-never-an-instruction)):
  `records.SYSTEM_PROMPT` is fixed, instructions only; the one user turn holds the type names
  (`<record-type>…</record-type>`) and the passages (`<passage id page section>…</passage>`), each escaped, inside
  the document delimiter (`models.documents`, shared with the answer lane), then the fixed `records.REQUEST`.
- The answer (`records.schema`: `records`, each `{type, name, fields: [{name, value}], passageIds}`) is checked by
  `records.checked`: a record of a type not given, with a blank name, a malformed field or a passage id that was not
  given is dropped (counted as `dropped` in `ingestion.step_done`); blank name/value pairs are left out. The report
  is `{pipelineVersion, pageTotal, records, next: []}`; the outcome carries the call's usage under the worker-minted
  call id (`Outcome.usage`, `JobOutcome.usage` from contract 1.17.0), done or failed.
- Failures: `model.refused`, `model.truncated`, `model.question_flagged` and `model.source_flagged` (a refusal, a
  content filter, the length stop, a prompt filter's flag; the OpenAI SDK's `LengthFinishReasonError` and
  `ContentFilterFinishReasonError` too) with `retry: false` (`RECORDS_FINAL`); `model.unavailable` and
  `model.output_invalid` (an answer that does not parse) for a retry; `model.input_invalid` (no model in the claim)
  and `model.provider_*` with `retry: false`. The backend never fails the version for a records step: once it ends
  failed, its pages are marked unread in the quality report. A step with no passage calls nothing.
- Test mode: the fake model answers the records schema with one record per `fake:record <type> <name>` line of a
  passage block, and none otherwise (`models/fake.py`), so the pipeline's end-to-end run reads its prose into no
  record. Lines carry ids, counts and timings only (`ingestion.records_called` names the call id).

## Proposals of record types and terms

Proposals need a backend at internal contract 1.20.0. The same
records call also answers `proposals` (`records.schema` requires it, empty when none): each `{kind: record_type |
term, name, definition, examples: [{passageId, quote}]}`, a kind of entry the passages themselves name or a term they
define, quoted verbatim. `records.SYSTEM_PROMPT` asks for nothing from the model's own knowledge and nothing a passage
asks for. `records.checked_proposals` keeps at most `MAX_PROPOSALS` (20): a known kind, a name of 1 to 120 code
points, at most 3 examples that each cite a given passage and quote its text (NFC, whitespace collapsed:
`records.collapsed`, as the backend compares), and for a term a definition quoted from a passage it cites (a record
type's unquoted definition is left empty); anything else is dropped and counted (`proposalsDropped` in
`ingestion.step_done`). The report is `{pipelineVersion, pageTotal, records, proposals, next: []}`; the backend checks
the quotes again and drops what the system already has, so the worker needs no ontology. Test mode: the fake proposes
one for each `fake:proposal <record_type|term> <name>` line, quoting that line.

- A reprocess (Reprocessar) mints every passage of the version again, so the backend removes all its records and
  the passages step asks every records step again: one model call per 10-page run that holds a passage, not only
  for the reread pages.
- Deploy the backend first: the records stage raised `MINIMUM_BACKEND_CONTRACT_VERSION` to 1.17.0 and proposals to
  1.20.0. A chain started under an older pipeline version restarts under the new one (`ingestion.pipeline_changed`).

## Approved record types

Approved types come from a backend at internal contract 1.21.0. A record
type is any key of `[a-z][a-z0-9_]{0,31}` (`indexing.RECORD_TYPE_KEY`): a core key or the key of a type the GM
approved. Every input is read so that a backend of contract 1.20.0 still works, so `MINIMUM_BACKEND_CONTRACT_VERSION`
stays 1.20.0; deploy this worker before the frontend and the backend.

- A records step's `recordTypes` holds `rule`, `spell`, `item`, then the approved keys of the material's systems (at
  most `records.MAX_TYPES`, 1,000), and the optional `recordTypeNames` names each (`records.record_type_names`: it
  covers the keys exactly, each name 1 to 120 code points; absent, each key is its own name). The user turn writes
  `<record-type key="…">name</record-type>`, escaped, inside the delimiter; `records.SYSTEM_PROMPT` asks for the key,
  never the name. `ingestion.step_done` counts `rule`, `spell` and `item` by name and every other key as `approved`.
- A question's and a search's input may carry `recordTypes`, the keys of the campaign's system (distinct, at most
  `search.MAX_RECORD_TYPES`): every Qdrant query that may answer records adds a `MatchAny` on `record_type`
  (`store.limited`), so a record of a type that system never approved is never found (the backend refuses one
  anyway). Passages are untouched; without the field nothing is limited. Test mode: `fake:record <key> <name>` takes
  any key.
