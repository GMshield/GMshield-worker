"""The fake chat model (test mode, Story 2.10): it answers for any provider, and nothing leaves the process.

It is a LangChain chat model, so graphs, tools and `output.stream_call` treat it exactly as a real one, and it shapes
its chunks as its provider's integration does: Chat Completions chunks (`finish_reason`, a `chatcmpl-` id in every
chunk, usage in a last empty chunk) for `azure-openai` and `openai`, Anthropic chunks (`msg_` id at the start,
`stop_reason` and usage at the end) for `anthropic`.

Its answer is deterministic. It cites, with `[[<id>]]` markers, the passage ids it was given (in tool results, else in
the user turn), streamed in small chunks so that markers split across them. Story 3.7: when the passages it was given
carry more than one tier (the `tier="…"` of each block, the backend's label), it answers as the tiers disagreeing: one
paragraph per tier in tier order (campaign, system, other), each opened by `[[tier:<tier>]]` and citing that tier's
passages. Story 3.8: when its system message allows model knowledge (it holds `MODEL_MARKER`, which only
`lanes.answer.MODEL_KNOWLEDGE_RULE` writes there), it adds a final paragraph opened by `[[tier:model]]`, with no
citation; with no passage that paragraph is the whole answer, with no sources-are-silent sentence. Directives in a user
turn change it:

- `fake:refusal`: no text, the provider's refusal stop (`content_filter`, `refusal`);
- `fake:outage`: the call fails before any chunk, as an unreachable provider does;
- `fake:truncated`: half the answer, then the provider's length stop (`length`, `max_tokens`);
- `fake:tool`: when `read_passages` is bound and no tool result is in the conversation yet, a call of `read_passages`
  with the passage ids of the user turn; once the results are in, the answer cites them.

Story 4.2: when the records schema (`RECORDS_TOOL`, as `ingestion.records` names it) is bound as structured output,
the answer is one call of it: a record for each `fake:record <type> <name>` line of a passage block (the type a record
type key, Story 4.4 part B: `fake:record talento Ataque Poderoso`) (`<passage
id="…" …>`), with one field and that passage's id, and no record otherwise, so the pipeline's end-to-end run reads
prose into no record. `fake:refusal` and `fake:truncated` give no call and their stop, `fake:outage` fails as above.
From Story 4.4 the call also holds a proposal for each `fake:proposal <record_type|term> <name>` line of a passage
block, which quotes that line as its example (and, for a term, as its definition), and none otherwise.

Story 4.3 part C: a record block of the user turn (`<record id="…" tier="…" …>`, as `lanes.answer.user_turn` writes
it after the passages) is cited by its id as a passage is, in the order the blocks come, with its tier like a
passage's.

Story 5.5 part A: an artifact's record block that names the record it overrides (`overrides="…"`, which
`lanes.answer.record_block` writes only when that record is handed too) always meets that record's block of another
tier (campaign and system), so the answer is one paragraph per tier, the artifact's campaign paragraph first: the fake
reads an override as the tiers disagreeing, as `lanes.answer.SYSTEM_PROMPT` tells a real model to.

Story 5.3 part A: when its system message is a draft's (it holds `DRAFT_MARKER`, which only `lanes.draft.DRAFT_PROMPT`
writes there), it writes a draft instead (`draft_text`): "Rascunho simulado (provider)" under a heading, one field
citing each id it was given, in their order and with no tier marker, or one sentence when it was given none; the model
paragraph and the directives work as for an answer.

Story 5.3 part B: when the draft's proposal schema (`PROPOSAL_TOOL`, as `lanes.draft.PROPOSAL_TITLE` names it) is
bound as structured output, the answer is one call of it: `{name, recordType}` from a `fake:draft <type> <name>` line of
the request (the `<question>` element only, never the draft or the record types; the type a record type key, or `none`
for null), else "Rascunho simulado" with the first record type key of the user turn (`<record-type key="…">`), or null
when it lists none. `fake:refusal` and `fake:truncated` give no call and their stop, as for the records schema.

Internal contract 1.34.0: when a turn's decision schema (`INTENT_TOOL`, as `lanes.turn.INTENT_TITLE` names it) is
bound as structured output, the answer is one call of it: `{kind: "draft"}` when the request (the `<question>` element
only, never an earlier turn) holds a `fake:draft` line or opens with a word that asks for content, after any polite
opening such as "poderia" or "could you" (`_opens_a_request`: crie, escreva, gere, monte, adicione, registre, defina,
anote, create, write, generate, build, draft, add, record, register, define); and, as the decision's tie rule says, when
the user turn's `<area>` is a creation assistant's (`_in_a_creation_area`) and the request holds no question mark: there
a
request that states content is a draft. Else `{kind: "question"}`. The answer's search plan (`lanes.plan`) is the rest
of a `fake:names <name> | <name>` line of the request as `names` and of a `fake:searches <query> | <query>` line as
`searches`, each an empty list without its line, so no recorded flow moves; its `readsRoll` is whether the request
holds `fake:reads-roll`. `fake:refusal` and `fake:truncated` give no
call and their stop, as for the other schemas.

The GM's own content: when a draft's system message holds the rules on it (`OWN_MARKER`, the words that open them in
`lanes.draft.DRAFT_PROMPT`) and the request (the `<question>` element) holds a `fake:own <text>` line (`OWN`), the draft
holds that text as one uncited line (`OWN_FIELD`) before its cited fields, and is written with no id too: content the
GM states is drafted whatever the search found. Without the line a draft is as before.

What the GM said earlier (internal contract 1.38.0): when an answer's system message names the own-content marker
(`SAID_MARKER`, which only `lanes.answer.HISTORY_RULE` writes there, so only with earlier turns) and the question (the
`<question>` element, never an earlier turn) holds a `fake:said <text>` line (`SAID`), the answer holds one more
paragraph opened by `SAID_MARKER`, uncited, with that text (`SAID_LEAD`), after everything drawn from the sources and
before the model paragraph. Without the marker in the system message, or without the line, an answer is as before; a
draft never writes it.

Story 7.3: when a draft's system message holds the fit rules (`FIT_MARKER`, the words that open them in
`lanes.draft.DRAFT_PROMPT`) and the request (the `<question>` element) asks for loot or an encounter (`_FIT_REQUEST`: a
word such as saque, tesouro, loot, treasure, encontro or encounter), the draft is fitted (`fit_text`): after its fields,
one line citing each passage whose text holds `fake:guidance` (`GUIDANCE`), or `NO_GUIDANCE` when none does, then a
`FIT_HEADING` section naming the request, the user turn's `<party>` (each unset value "não definido", the whole party
"não definido" without one) and the guidance passages' ids. Any other draft, and a draft given no id, is as before.

Story 7.4: when a draft's system message holds the mechanics rules (`MECHANICS_MARKER`, the words that open them in
`lanes.draft.DRAFT_PROMPT`) and the request (the `<question>` element) asks how the system expresses an idea
(`_MECHANICS_REQUEST`: a word starting with mecânic, mechanic or express), the draft is an idea's mechanics
(`mechanics_text`), whatever the fit would say: under the draft's heading, a `COVERED_HEADING` section citing each
passage or record whose text holds `fake:mechanic` (`MECHANIC`), in the order given, then an `ADD_HEADING` section with
one uncited line (`TO_ADD`); when no block holds it, only the draft's nothing-fits sentence, with no heading and no id.
The model paragraph and the directives work as for any draft.

Story 7.5 part A: when the rule check's schema (`CONFLICTS_TOOL`, as `lanes.conflict.CONFLICT_TITLE` names it) is bound
as structured output, the answer is one call of it: `{conflicts}` with one conflict for each record block of the user
turn (`<record id="…" …>`, read through `_DATA_BLOCK`) whose text holds `fake:conflict` (`CONFLICT`), in the order
given, each with the fixed sentence `CONFLICT_SENTENCE`; none when no block holds it. `fake:refusal` and
`fake:truncated` give no call and their stop, `fake:outage` fails, as for the records schema.

Story 7.6 part A: when the balance check's schema (`BALANCE_TOOL`, as `lanes.balance.BALANCE_TITLE` names it) is bound
as structured output, the answer is one call of it. When the checked content (the `<checked …>` element of the user
turn) holds `fake:level` (`LEVEL`), the level is `FAKE_LEVEL`, the comparable ids are those of the record blocks (read
through `_DATA_BLOCK`) whose text holds `fake:same` (`SAME`), in the order given, and the values are the fixed
`BALANCE_VALUES` (one above, one within); otherwise there is no level, no id and no value. `fake:refusal`,
`fake:truncated` and `fake:outage` work as for the rule check.

Internal contract 1.35.0: when a proposal advice's schema (`ADVICE_TOOL`, as `lanes.advice.ADVICE_TITLE` names it) is
bound as structured output, the answer is one call of it (`fake_advice`), read from the user turn's `<proposal …>` and
`<candidate id="…">` elements: `reject` when the proposal holds `fake:reject` (`ADVICE_REJECT`); `rename` to the
proposal's name followed by `ADVICE_SUFFIX` when it holds `fake:rename` (`ADVICE_RENAME`); `merge` into the first
candidate when it holds `fake:merge` (`ADVICE_MERGE`) and there is a candidate; with no directive, `merge` into the
first candidate of the proposal's own name (case and spacing aside), else that `rename`. The reason is the fixed
sentence of the action (`ADVICE_REASONS`) in the language the task line ends with (`(en).`, else pt-BR).
`fake:refusal`, `fake:truncated` and `fake:outage` work as for the rule check.

The standalone search query: when its schema (`QUERY_TOOL`, as `lanes.standalone.QUERY_TITLE` names it) is bound as
structured output, the answer is one call of it (`fake_query`), read from the question (the `<question>` element only,
never an earlier turn): `{standalone: false, query}` with the rest of a `fake:search <query>` line (`SEARCH`) of the
question, else `{standalone: true, query: ""}`, so a question is searched as written unless it asks otherwise and no
recorded flow moves. A question that holds `fake:search-refusal` (`SEARCH_REFUSAL`) gets the provider's refusal stop
for this call only (the answer that follows is written as usual), which proves the fallback; `fake:refusal`,
`fake:truncated` and `fake:outage` work as for the other schemas.

Story 3.10: the earlier turns of a conversation (`<earlier-turn>` elements, as `lanes.answer.user_turn` writes them) are
left out before anything is read from a user turn, so a directive or an id in an earlier question or answer neither
changes the answer nor is cited: directives and cited ids come from the question and the passages only. Internal
contract 1.37.0: the conversation's summary (a `<conversation-summary>` element, as `lanes.summary.summary_block` writes
it) is left out the same way.

The conversation's summary (internal contract 1.37.0): when its schema (`SUMMARY_TOOL`, as `lanes.summary.SUMMARY_TITLE`
names it) is bound as structured output, the answer is one call of it (`fake_summary`): `{summary}` with a fixed
sentence that counts the turns of the user turn (its `<earlier-turn>` elements), followed by `SUMMARY_MERGED` when the
user turn holds a summary so far. Nothing of a turn's text is copied, so no recorded flow depends on one. The call has
no question, so its directives are read from the turns themselves: a turn that holds `fake:summary-refusal`
(`SUMMARY_REFUSAL`) gets the provider's refusal stop, `fake:summary-truncated` (`SUMMARY_TRUNCATED`) its length stop,
`fake:summary-outage` (`SUMMARY_OUTAGE`) an outage, and `fake:summary-long` (`SUMMARY_LONG`) a summary one code point
past the backend's limit. No other directive of a turn is read (`fake:refusal` in an old question changes nothing).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import ModelConnectionError
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from gmshield_worker.models.providers import ANTHROPIC

REFUSAL = "fake:refusal"
OUTAGE = "fake:outage"
TRUNCATED = "fake:truncated"
TOOL = "fake:tool"
READ_PASSAGES = "read_passages"
# Story 4.2: the records step's structured output, and the line that asks the fake for one record.
RECORDS_TOOL = "extracted_records"
RECORD = "fake:record"
_RECORD_BLOCK = re.compile(r'<passage id="([0-9a-f-]{36}|p[0-9]{1,4})"[^>]*>(.*?)</passage>', re.ASCII | re.DOTALL)
# The name starts with a character that is no blank, so no run of blanks is ever matched two ways (linear).
_RECORD_LINE = re.compile(r"fake:record[ \t]+([a-z][a-z0-9_]{0,31})[ \t]+([^\s<][^\n<]{0,199})")
# Story 5.3 part B: the draft's proposal schema, the line of the request that sets its answer (the same linear shape
# as a record's line), the request element and a record type block of the proposal's user turn.
PROPOSAL_TOOL = "draft_proposal"
DRAFT_PROPOSAL = "fake:draft"
DRAFT_DEFAULT_NAME = "Rascunho simulado"
_DRAFT_LINE = re.compile(r"fake:draft[ \t]+([a-z][a-z0-9_]{0,31})[ \t]+([^\s<][^\n<]{0,199})")
_QUESTION = re.compile(r"<question>(.*?)</question>", re.DOTALL)
_RECORD_TYPE = re.compile(r'<record-type key="([a-z][a-z0-9_]{0,31})">', re.ASCII)
# Internal contract 1.34.0: a turn's decision schema, and the words that open a request for content.
INTENT_TOOL = "turn_intent"
# The search plan a decision's answer holds (the same linear shape as a record's line).
NAMES = "fake:names"
SEARCHES = "fake:searches"
READS_ROLL = "fake:reads-roll"
_NAMES_LINE = re.compile(r"fake:names[ \t]+([^\s<][^\n<]{0,499})")
_SEARCHES_LINE = re.compile(r"fake:searches[ \t]+([^\s<][^\n<]{0,999})")
_INTENT_OPENERS = ("por favor", "please", "poderia", "pode", "could you", "can you", "would you")
_INTENT_VERBS = frozenset(
    {
        "crie", "criar", "escreva", "gere", "monte", "adicione", "adicionar", "registre", "registrar", "defina",
        "definir", "anote", "anotar", "create", "write", "generate", "build", "draft", "add", "record", "register",
        "define",
    }
)  # fmt: skip


def _opens_a_request(asked: str) -> bool:
    """Whether `asked` opens with a word that asks for content, after one polite opener at most ("poderia",
    "could you"). Plain string steps, not a regular expression: an optional group followed by runs of blanks is
    matched in more than one way, which SonarQube refuses (S8786)."""
    rest = asked.lstrip().lower()
    for opener in _INTENT_OPENERS:
        after = rest[len(opener) :]
        if rest.startswith(opener) and after[:1] in (",", " ", "\t", "\n", "\r"):
            rest = after.lstrip(", \t\n\r")
            break
    word = []
    for char in rest:
        if not (char.isalnum() or char == "_"):
            break
        word.append(char)
    return "".join(word) in _INTENT_VERBS


# The area of a creation assistant in a decision's user turn, as `lanes.turn.AREA_LABELS` describes each of them.
# Plain string steps, not a regular expression: "[^<]*" before a literal is matched in more than one way, which
# SonarQube refuses (S8786).
_AREA_OPEN = "<area>"
_AREA_CLOSE = "</area>"
_CREATION_WORDS = "creation assistant"


def _in_a_creation_area(text: str) -> bool:
    """Whether an `<area>` element of `text` describes a creation assistant."""
    start = text.find(_AREA_OPEN)
    while start >= 0:
        end = text.find(_AREA_CLOSE, start)
        if end < 0:
            return False
        if _CREATION_WORDS in text[start + len(_AREA_OPEN) : end]:
            return True
        start = text.find(_AREA_OPEN, end)
    return False


# The GM's own content: the words that open its rules in a draft's system message (`lanes.draft.OWN_RULES`), the line of
# the request that states content (the same linear shape as a record's line) and the draft's uncited line for it.
OWN_MARKER = "The GM's own content is what the request itself states"
OWN = "fake:own"
_OWN_LINE = re.compile(r"fake:own[ \t]+([^\s<][^\n<]{0,499})")
OWN_FIELD = "- Do mestre: "
# Internal contract 1.38.0: the marker `lanes.answer.HISTORY_RULE` names for what the GM stated earlier
# (`lanes.answer.OWN_MARKER`), the line of the question that asks the fake for such a paragraph (the same linear shape)
# and the paragraph's opening words.
SAID_MARKER = "[[tier:own]]"
SAID = "fake:said"
_SAID_LINE = re.compile(r"fake:said[ \t]+([^\s<][^\n<]{0,499})")
SAID_LEAD = "Você disse antes nesta conversa, e não vem das fontes: "
# Story 4.4: the line that asks the fake for one proposal, which quotes the line itself (the same linear shape).
PROPOSAL = "fake:proposal"
_PROPOSAL_LINE = re.compile(r"fake:proposal[ \t]+(record_type|term)[ \t]+([^\s<][^\n<]{0,119})")
# The ids a text holds, in order: a source's own anywhere in it, and a short one (`lanes.short_ids`) only where a data
# block of the user turn names itself by it.
_PASSAGE_ID = re.compile(
    r'(?<=<passage id=")p[0-9]{1,4}(?=")|(?<=<record id=")r[0-9]{1,4}(?=")'
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.ASCII,
)
# A data block's id and tier, as `lanes.answer.user_turn` writes them: a passage's or (Story 4.3 part C) a record's.
_TIERED = re.compile(r'<(?:passage|record) id="([0-9a-f-]{36}|[pr][0-9]{1,4})" tier="([a-z]+)"', re.ASCII)
TIER_ORDER = ("campaign", "system", "other")
# Story 3.8: the marker the model-knowledge rule names in the system message, and that opens the fake's model paragraph.
MODEL_MARKER = "[[tier:model]]"
# Story 5.3 part A: the words that open a draft's system message (`lanes.draft.DRAFT_PROMPT`), which tell the fake to
# write a draft instead of an answer.
DRAFT_MARKER = "You write a draft of game content"
_CHUNK = 7
# Story 7.3: the words that open the fit rules of a draft's system message (`lanes.draft.FIT_RULES`), the request words
# of a loot or encounter draft, the passage line that marks treasure or difficulty guidance, the user turn's party
# element (`lanes.answer.party_block`), and the fitted draft's texts.
FIT_MARKER = "When the request is for loot"
_FIT_REQUEST = re.compile(r"\b(?:saques?|tesouros?|loot|treasure|encontros?|encounters?)\b", re.IGNORECASE)
GUIDANCE = "fake:guidance"
_PARTY = re.compile(r'<party(?: size="([0-9]{1,6})")?(?: level="([0-9]{1,6})")?/>', re.ASCII)
FIT_HEADING = "## Base do ajuste"
NO_GUIDANCE = "As fontes não trazem orientação de tesouro nem de dificuldade: nenhum patamar, raridade ou dificuldade."
UNSET = "não definido"
# Story 7.4: the words that open the mechanics rules of a draft's system message (`lanes.draft.MECHANICS_RULES`), the
# request words of an idea to express in the system's mechanics, the line that marks a close mechanic in a passage or a
# record block, and the mechanics draft's texts.
MECHANICS_MARKER = "When the request describes an idea"
_MECHANICS_REQUEST = re.compile(r"\b(?:mecânic|mechanic|express)", re.IGNORECASE)
MECHANIC = "fake:mechanic"
_DATA_BLOCK = re.compile(
    r'<(?:passage|record) id="([0-9a-f-]{36}|[pr][0-9]{1,4})"[^>]*>(.*?)</(?:passage|record)>', re.DOTALL
)
COVERED_HEADING = "## O que o sistema já cobre"
ADD_HEADING = "## O que você precisaria acrescentar"
TO_ADD = "- O restante da ideia, sem número nem escala: fica por sua conta."
# Story 7.5 part A: the rule check's structured output, the line of a record block that marks a conflict, and the
# fixed sentence of each conflict.
CONFLICTS_TOOL = "rule_conflicts"
CONFLICT = "fake:conflict"
CONFLICT_SENTENCE = "A regra nova contradiz esta regra simulada."
# Story 7.6 part A: the balance check's structured output, the line of the checked content that gives it a level, the
# line of a record block that marks it of the same level, and the fake's fixed level and values.
BALANCE_TOOL = "balance_check"
LEVEL = "fake:level"
SAME = "fake:same"
FAKE_LEVEL = "nível falso"
BALANCE_VALUES = (
    {"name": "Bônus", "verdict": "above", "explanation": "Os registros do mesmo nível dão menos; este dá mais."},
    {"name": "Custo", "verdict": "within", "explanation": "Dentro do que os registros do mesmo nível cobram."},
)
_CHECKED = re.compile(r"<checked [^>]*>(.*?)</checked>", re.DOTALL)
# Internal contract 1.35.0: a proposal advice's structured output, the directives of a proposal block, what a renamed
# proposal's name ends with, a candidate's block (`lanes.advice.candidate_block`) and each action's fixed reason.
ADVICE_TOOL = "proposal_advice"
ADVICE_REJECT = "fake:reject"
ADVICE_RENAME = "fake:rename"
ADVICE_MERGE = "fake:merge"
ADVICE_SUFFIX = " (2)"
ADVICE_NAME_MAX = 120
_CANDIDATE = re.compile(r'<candidate id="([0-9a-fA-F-]{36})"><name>(.*?)</name>', re.DOTALL)
ADVICE_REASONS = {
    "pt-BR": {
        "rename": "Sugestão simulada: é outra coisa com o mesmo nome, então um nome próprio resolve.",
        "merge": "Sugestão simulada: a proposta nomeia a mesma coisa que já existe.",
        "reject": "Sugestão simulada: a proposta não é um tipo nem um termo útil.",
    },
    "en": {
        "rename": "Simulated suggestion: it is a different thing with the same name, so a name of its own settles it.",
        "merge": "Simulated suggestion: the proposal names the same thing that already exists.",
        "reject": "Simulated suggestion: the proposal is not a useful type or term.",
    },
}
# The standalone search query's structured output (`lanes.standalone`), the line of the question that sets its answer
# (the same linear shape as a record's line) and the directive that refuses this call alone.
QUERY_TOOL = "search_query"
SEARCH = "fake:search"
SEARCH_REFUSAL = "fake:search-refusal"
_SEARCH_LINE = re.compile(r"fake:search[ \t]+([^\s<][^\n<]{0,499})")
# Internal contract 1.37.0: the conversation summary's structured output (`lanes.summary`), its fixed texts, the
# directives a turn to fold may hold, and the summary element a prompt holds.
SUMMARY_TOOL = "conversation_summary"
SUMMARY_SENTENCE = "Resumo simulado de {turns} turno(s) anteriores da conversa."
SUMMARY_MERGED = " Inclui o resumo anterior."
SUMMARY_REFUSAL = "fake:summary-refusal"
SUMMARY_TRUNCATED = "fake:summary-truncated"
SUMMARY_OUTAGE = "fake:summary-outage"
SUMMARY_LONG = "fake:summary-long"
SUMMARY_LIMIT = 2400
_SUMMARY_OPEN = "<conversation-summary>"
_SUMMARY_CLOSE = "</conversation-summary>"
# Story 3.10: an earlier turn of the conversation, as `lanes.answer.user_turn` writes it (its text escaped inside).
_EARLIER_OPEN = "<earlier-turn>"
_EARLIER_CLOSE = "</earlier-turn>"


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else str(message.text)


def _without(text: str, opening: str, closing: str) -> str:
    """The text without its elements between `opening` and `closing`: each is cut out whole."""
    kept: list[str] = []
    start = 0
    while (opened := text.find(opening, start)) != -1:
        closed = text.find(closing, opened)
        if closed == -1:
            break
        kept.append(text[start:opened])
        start = closed + len(closing)
    kept.append(text[start:])
    return "".join(kept)


def _without_history(text: str) -> str:
    """The text without its earlier turns (Story 3.10) and without the conversation's summary (contract 1.37.0): each
    `<earlier-turn>` and `<conversation-summary>` element is cut out whole."""
    return _without(_without(text, _EARLIER_OPEN, _EARLIER_CLOSE), _SUMMARY_OPEN, _SUMMARY_CLOSE)


def fake_summary(text: str) -> dict[str, str]:
    """The fake's conversation summary (internal contract 1.37.0), as the module says, from the whole user turn
    `text`: `SUMMARY_SENTENCE` with the count of its `<earlier-turn>` elements, then `SUMMARY_MERGED` when it holds a
    summary so far; one code point past `SUMMARY_LIMIT` when a turn holds `SUMMARY_LONG`."""
    summary = SUMMARY_SENTENCE.format(turns=text.count(_EARLIER_OPEN))
    if _SUMMARY_OPEN in text:
        summary += SUMMARY_MERGED
    if SUMMARY_LONG in text:
        summary = summary.ljust(SUMMARY_LIMIT + 1, ".")
    return {"summary": summary}


def _digest(messages: Sequence[BaseMessage]) -> str:
    joined = "\x00".join(f"{message.type}:{_text(message)}" for message in messages)
    return hashlib.sha256(joined.encode()).hexdigest()[:24]


def fake_records(text: str) -> list[dict[str, Any]]:
    """The fake's records (Story 4.2): one per `fake:record <type> <name>` line of each passage block, in order."""
    found: list[dict[str, Any]] = []
    for passage_id, body in _RECORD_BLOCK.findall(text):
        for kind, name in _RECORD_LINE.findall(body):
            found.append(
                {
                    "type": kind,
                    "name": name.strip(),
                    "fields": [{"name": "Fonte", "value": "simulada"}],
                    "passageIds": [passage_id],
                }
            )
    return found


def fake_proposals(text: str) -> list[dict[str, Any]]:
    """The fake's proposals (Story 4.4): one per `fake:proposal <record_type|term> <name>` line of each passage block,
    in order, quoting the line itself as its example (and a term's definition)."""
    found: list[dict[str, Any]] = []
    for passage_id, body in _RECORD_BLOCK.findall(text):
        for match in _PROPOSAL_LINE.finditer(body):
            kind, quote = match.group(1), match.group(0).strip()
            found.append(
                {
                    "kind": kind,
                    "name": match.group(2).strip(),
                    "definition": quote if kind == "term" else "",
                    "examples": [{"passageId": passage_id, "quote": quote}],
                }
            )
    return found


def fake_draft_proposal(text: str) -> dict[str, str | None]:
    """The fake's draft proposal (Story 5.3 part B), as the module says: from the request's `fake:draft` line, else
    `DRAFT_DEFAULT_NAME` with the first record type key listed."""
    request = _QUESTION.search(text)
    line = _DRAFT_LINE.search(request.group(1)) if request is not None else None
    if line is not None:
        kind = line.group(1)
        return {"name": html.unescape(line.group(2).strip()), "recordType": None if kind == "none" else kind}
    first = _RECORD_TYPE.search(text)
    return {"name": DRAFT_DEFAULT_NAME, "recordType": first.group(1) if first is not None else None}


def fake_intent(text: str) -> dict[str, Any]:
    """The fake's decision on a turn (internal contract 1.34.0), as the module says: `draft` for a request with a
    `fake:draft` line, one that opens with a word asking for content, or one with no question mark in a creation
    assistant; else `question`."""
    # The request is the user turn's last `<question>`: the last turn's own comes before it, inside the delimiter.
    requests = _QUESTION.findall(text)
    asked = html.unescape(requests[-1]) if requests else ""
    wanted = DRAFT_PROPOSAL in asked or _opens_a_request(asked)
    stated = "?" not in asked and _in_a_creation_area(text)
    return {
        "kind": "draft" if wanted or stated else "question",
        "names": _listed(_NAMES_LINE, asked),
        "searches": _listed(_SEARCHES_LINE, asked),
        "readsRoll": READS_ROLL in asked,
        "language": "other",
    }


def _listed(line: re.Pattern[str], asked: str) -> list[str]:
    """The texts of the request's directive line, split at each `|`; none without the line."""
    found = line.search(asked)
    return [html.unescape(part.strip()) for part in found.group(1).split("|")] if found is not None else []


def stated_content(system: str, asked: str) -> str | None:
    """The GM's own content of this draft: the text of the request's `fake:own` line when the system message holds
    `OWN_MARKER`; None otherwise."""
    if OWN_MARKER not in system:
        return None
    request = _QUESTION.search(asked)
    line = _OWN_LINE.search(request.group(1)) if request is not None else None
    return html.unescape(line.group(1).strip()) if line is not None else None


def said_earlier(system: str, asked: str) -> str | None:
    """What the GM said earlier, for this answer (internal contract 1.38.0): the text of the question's `fake:said`
    line when the system message names `SAID_MARKER`; None otherwise."""
    if SAID_MARKER not in system:
        return None
    request = _QUESTION.search(asked)
    line = _SAID_LINE.search(request.group(1)) if request is not None else None
    return html.unescape(line.group(1).strip()) if line is not None else None


def fake_query(text: str) -> dict[str, Any]:
    """The fake's standalone search query, as the module says: the rest of the question's `fake:search` line as the
    query, else the question as standing alone."""
    # The question is the user turn's last `<question>`; the earlier turns were cut out before `text` was read.
    requests = _QUESTION.findall(text)
    line = _SEARCH_LINE.search(requests[-1]) if requests else None
    if line is None:
        return {"standalone": True, "query": ""}
    return {"standalone": False, "query": html.unescape(line.group(1).strip())}


def fake_conflicts(text: str) -> dict[str, Any]:
    """The fake's rule check (Story 7.5 part A): one conflict with `CONFLICT_SENTENCE` for each data block of `text` (a
    rule check's are records) whose body holds `CONFLICT`, in order, each once."""
    ids = dict.fromkeys(record_id for record_id, body in _DATA_BLOCK.findall(text) if CONFLICT in body)
    return {"conflicts": [{"recordId": record_id, "disagreement": CONFLICT_SENTENCE} for record_id in ids]}


def fake_balance(text: str) -> dict[str, Any]:
    """The fake's balance check (Story 7.6 part A): `FAKE_LEVEL`, the ids of the record blocks of `text` whose body
    holds `SAME` (in order, each once) and `BALANCE_VALUES` when the checked content holds `LEVEL`; no level, no id and
    no value otherwise."""
    checked = _CHECKED.search(text)
    if checked is None or LEVEL not in checked.group(1):
        return {"level": None, "comparableIds": [], "values": []}
    ids = dict.fromkeys(record_id for record_id, body in _DATA_BLOCK.findall(text) if SAME in body)
    return {"level": FAKE_LEVEL, "comparableIds": list(ids), "values": [dict(value) for value in BALANCE_VALUES]}


def _between(text: str, opened: str, closed: str) -> str:
    """What `text` holds between its first `opened` and the first `closed` after it; nothing without both."""
    start = text.find(opened)
    end = text.find(closed, start + len(opened)) if start != -1 else -1
    return text[start + len(opened) : end] if end != -1 else ""


def _folded(name: str) -> str:
    """A name with case and spacing aside."""
    return " ".join(html.unescape(name).split()).casefold()


def fake_advice(text: str) -> dict[str, Any]:
    """The fake's proposal advice (internal contract 1.35.0), as the module says: a directive of the proposal block
    decides, else a candidate of the proposal's own name is merged into, else the proposal is renamed."""
    proposal = _between(text, "<proposal ", "</proposal>")
    name = " ".join(html.unescape(_between(proposal, "<name>", "</name>")).split())
    candidates = _CANDIDATE.findall(text)
    reasons = ADVICE_REASONS["en" if text.rstrip().endswith("(en).") else "pt-BR"]
    target: str | None = None
    if ADVICE_REJECT in proposal:
        return {"action": "reject", "name": None, "targetId": None, "reason": reasons["reject"]}
    if ADVICE_MERGE in proposal and candidates:
        target = candidates[0][0]
    elif ADVICE_RENAME not in proposal:
        target = next((one for one, other in candidates if _folded(other) == name.casefold()), None)
    if target is not None:
        return {"action": "merge", "name": None, "targetId": target, "reason": reasons["merge"]}
    renamed = name[: ADVICE_NAME_MAX - len(ADVICE_SUFFIX)].strip() + ADVICE_SUFFIX
    return {"action": "rename", "name": renamed, "targetId": None, "reason": reasons["rename"]}


def answer_text(
    provider: str,
    ids: Sequence[str],
    tiers: Mapping[str, str] | None = None,
    *,
    model_knowledge: bool = False,
    said: str | None = None,
) -> str:
    """The fake's answer: one cited statement per id, or the sources-are-silent sentence without any. With the ids of
    more than one tier (`tiers`: id to tier), one paragraph per tier in tier order, each opened by its tier marker.
    With `model_knowledge`, a last paragraph opened by `MODEL_MARKER`, uncited; with no id, only that paragraph. With
    `said` (from `said_earlier`), a paragraph opened by `SAID_MARKER` with `SAID_LEAD` and that text, uncited, after
    what the sources say (the sources-are-silent sentence without any id) and before the model paragraph."""
    model = f"{MODEL_MARKER}Conhecimento do modelo simulado ({provider}): em geral, a regra vale assim."
    silent = f"Resposta simulada ({provider}): as fontes não dizem nada sobre isso."
    sourced = _sourced_text(provider, ids, tiers) if ids else None
    if said is None:
        if sourced is None:
            return model if model_knowledge else silent
        return f"{sourced}\n\n{model}" if model_knowledge else sourced
    own = f"{SAID_MARKER}{SAID_LEAD}{said}"
    parts = [sourced or silent, own]
    if model_knowledge:
        parts.append(model)
    return "\n\n".join(parts)


def draft_model_paragraph(provider: str) -> str:
    """The uncited model paragraph a fake draft ends with when model knowledge is on, opened by `MODEL_MARKER`."""
    return f"{MODEL_MARKER}Conhecimento do modelo simulado ({provider}): em geral, assim se faz."


def draft_text(
    provider: str,
    ids: Sequence[str],
    *,
    model_knowledge: bool = False,
    fit: str | None = None,
    own: str | None = None,
) -> str:
    """The fake's draft (Story 5.3 part A): a heading naming "Rascunho simulado (provider)", then one cited field per
    id in the order given (the backend's tier order, campaign first), with no tier marker; without any id, one sentence
    saying nothing fits. Story 7.3: a fitted draft's `fit` (`fit_text`) follows its fields. With `model_knowledge`, a
    last paragraph opened by `MODEL_MARKER`, uncited, as `answer_text` adds it; with no id, only that paragraph. The
    GM's own content (`own`, from `stated_content`) is one uncited line, `OWN_FIELD` and the text, before the cited
    fields; such a draft is written without any id too, never as the nothing-fits sentence."""
    model = draft_model_paragraph(provider)
    if not ids and own is None:
        return model if model_knowledge else f"Rascunho simulado ({provider}): nada nas fontes serve para este pedido."
    lines = [f"{OWN_FIELD}{own}"] if own is not None else []
    lines += [f"- Elemento {number}: da fonte ✓[[{source}]]" for number, source in enumerate(ids, 1)]
    fields = "\n".join(lines)
    drafted = f"## Rascunho simulado ({provider})\n\n{fields}\n\nFim."
    if fit is not None:
        drafted = f"{drafted}\n\n{fit}"
    return f"{drafted}\n\n{model}" if model_knowledge else drafted


def mechanics_text(provider: str, close: Sequence[str], *, model_knowledge: bool = False) -> str:
    """An idea's mechanics (Story 7.4): under the draft's heading, the `COVERED_HEADING` section citing each `close`
    id in order, then the `ADD_HEADING` section with `TO_ADD`, uncited; without a close id, `draft_text`'s nothing-fits
    sentence. With `model_knowledge`, the last paragraph is `draft_model_paragraph`."""
    if not close:
        return draft_text(provider, [], model_knowledge=model_knowledge)
    covered = "\n".join(f"- Mecânica {number}: da fonte ✓[[{source}]]" for number, source in enumerate(close, 1))
    drafted = f"## Rascunho simulado ({provider})\n\n{COVERED_HEADING}\n\n{covered}\n\n{ADD_HEADING}\n\n{TO_ADD}"
    return f"{drafted}\n\n{draft_model_paragraph(provider)}" if model_knowledge else drafted


def expressed(system: str, asked: str, given: str) -> list[str] | None:
    """Story 7.4: the ids of the close mechanics (each passage or record block of `given` holding `MECHANIC`, in order)
    when the system message holds `MECHANICS_MARKER` and the request asks how the system expresses an idea; None
    otherwise."""
    if MECHANICS_MARKER not in system:
        return None
    request = _QUESTION.search(asked)
    wanted = html.unescape(request.group(1)) if request is not None else ""
    if _MECHANICS_REQUEST.search(wanted) is None:
        return None
    return list(dict.fromkeys(block_id for block_id, body in _DATA_BLOCK.findall(given) if MECHANIC in body))


def fit_text(request: str, guidance: Sequence[str], size: str | None, level: str | None) -> str:
    """The fit of a loot or encounter draft (Story 7.3): a line citing each guidance passage (or `NO_GUIDANCE` without
    one), then the `FIT_HEADING` section: the request as the creature, the party (`UNSET` for an unset value, or for the
    whole party without one) and the guidance ids."""
    cited = " ".join(f"✓[[{passage_id}]]" for passage_id in guidance)
    lead = f"Ajuste simulado: conforme a orientação das fontes {cited}" if guidance else NO_GUIDANCE
    party = UNSET if size is None and level is None else f"{size or UNSET} jogadores, nível {level or UNSET}"
    sources = cited or "nenhuma"
    creature = " ".join(request.split())
    return f"{lead}\n\n{FIT_HEADING}\n\n- Criatura: {creature}\n- Grupo: {party}\n- Orientação: {sources}"


def fitted(system: str, asked: str, given: str) -> str | None:
    """Story 7.3: the fit of this draft (`fit_text`) when its system message holds `FIT_MARKER` and its request asks
    for loot or an encounter; None otherwise."""
    if FIT_MARKER not in system:
        return None
    request = _QUESTION.search(asked)
    wanted = html.unescape(request.group(1)) if request is not None else ""
    if _FIT_REQUEST.search(wanted) is None:
        return None
    guidance = [passage_id for passage_id, body in _RECORD_BLOCK.findall(given) if GUIDANCE in body]
    party = _PARTY.search(asked)
    size, level = (party.group(1), party.group(2)) if party is not None else (None, None)
    return fit_text(wanted, list(dict.fromkeys(guidance)), size, level)


def _sourced_text(provider: str, ids: Sequence[str], tiers: Mapping[str, str] | None) -> str:
    """The cited part of `answer_text`, as it says."""
    by_tier: dict[str, list[str]] = {}
    for passage_id in ids:
        by_tier.setdefault((tiers or {}).get(passage_id, ""), []).append(passage_id)
    if len(by_tier) < 2 or "" in by_tier:
        statements = [f"Trecho {number} confirma a regra ✓[[{passage_id}]]" for number, passage_id in enumerate(ids, 1)]
        return f"Resposta simulada ({provider}): " + " ".join(statements) + " Fim."
    paragraphs: list[str] = []
    number = 0
    for tier in sorted(by_tier, key=lambda name: TIER_ORDER.index(name) if name in TIER_ORDER else len(TIER_ORDER)):
        statements = []
        for passage_id in by_tier[tier]:
            number += 1
            statements.append(f"Trecho {number} confirma a regra ✓[[{passage_id}]]")
        lead = f"Resposta simulada ({provider}):" if not paragraphs else "Alternativa:"
        paragraphs.append(f"[[tier:{tier}]]{lead} " + " ".join(statements))
    return "\n\n".join(paragraphs) + " Fim."


class FakeChatModel(BaseChatModel):
    """A deterministic chat model shaped like `provider`'s integration."""

    provider: str
    model_id: str = "fake"

    @property
    def _llm_type(self) -> str:
        return "gmshield-fake"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        del tool_choice
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        whole: AIMessageChunk | None = None
        for generation in self._stream(messages, stop, run_manager, **kwargs):
            chunk = generation.message
            if isinstance(chunk, AIMessageChunk):
                whole = chunk if whole is None else whole + chunk
        message = (
            AIMessage(content="")
            if whole is None
            else AIMessage(**whole.model_dump(exclude={"type", "tool_call_chunks", "chunk_position"}))
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del stop, run_manager
        asked = " ".join(_without_history(_text(message)) for message in messages if isinstance(message, HumanMessage))
        if OUTAGE in asked:
            raise ModelConnectionError("fake outage")
        results = [message for message in messages if isinstance(message, ToolMessage)]
        tools = {tool.get("function", {}).get("name") for tool in kwargs.get("tools") or []}
        digest = _digest(messages)
        anthropic = self.provider == ANTHROPIC
        response_id = f"msg_fake{digest}" if anthropic else f"chatcmpl-fake{digest}"
        words = sum(len(_text(message).split()) for message in messages)

        if RECORDS_TOOL in tools or SUMMARY_TOOL in tools:
            # The fold call has no question: its turns are the data, and its own directives are read from them.
            whole = " ".join(_text(message) for message in messages if isinstance(message, HumanMessage))
            yield from (
                self._records(asked, response_id, words, anthropic=anthropic, digest=digest)
                if RECORDS_TOOL in tools
                else self._summary(whole, response_id, words, anthropic=anthropic, digest=digest)
            )
            return

        # The one-call structured answers (Stories 5.3, 7.5, 7.6, a turn's decision, a proposal's advice and the
        # standalone search query), each read from the user turn.
        answers: dict[str, Callable[[str], Mapping[str, Any]]] = {
            ADVICE_TOOL: fake_advice,
            BALANCE_TOOL: fake_balance,
            CONFLICTS_TOOL: fake_conflicts,
            PROPOSAL_TOOL: fake_draft_proposal,
            INTENT_TOOL: fake_intent,
            QUERY_TOOL: fake_query,
        }
        for tool, answer in answers.items():
            if tool in tools:
                # `fake:search-refusal` refuses the standalone query's call alone.
                stops = f"{asked} {REFUSAL}" if tool == QUERY_TOOL and SEARCH_REFUSAL in asked else asked
                yield from self._structured(
                    tool, answer(asked), stops, response_id, words, anthropic=anthropic, digest=digest
                )
                return

        if TOOL in asked and READ_PASSAGES in tools and not results:
            ids = list(dict.fromkeys(_PASSAGE_ID.findall(asked)))
            call = tool_call_chunk(
                name=READ_PASSAGES, args=json.dumps({"ids": ids}), id=f"call_fake{digest[:12]}", index=0
            )
            yield self._chunk(AIMessageChunk(content="", tool_call_chunks=[call]), response_id, first=True)
            yield self._last("tool_use" if anthropic else "tool_calls", response_id, words, 1)
            return

        given = " ".join(_text(message) for message in results) if results else asked
        tiers = {passage_id: tier for passage_id, tier in _TIERED.findall(given)}
        system = " ".join(_text(message) for message in messages if isinstance(message, SystemMessage))
        model_knowledge = MODEL_MARKER in system
        cited = list(dict.fromkeys(_PASSAGE_ID.findall(given)))
        if DRAFT_MARKER in system and (close := expressed(system, asked, given)) is not None:
            text = mechanics_text(self.provider, close, model_knowledge=model_knowledge)
        elif DRAFT_MARKER in system:
            fit = fitted(system, asked, given)
            own = stated_content(system, asked)
            text = draft_text(self.provider, cited, model_knowledge=model_knowledge, fit=fit, own=own)
        else:
            said = said_earlier(system, asked)
            text = answer_text(self.provider, cited, tiers, model_knowledge=model_knowledge, said=said)
        if REFUSAL in asked:
            text, stop_reason = "", "refusal" if anthropic else "content_filter"
        elif TRUNCATED in asked:
            text, stop_reason = text[: len(text) // 2], "max_tokens" if anthropic else "length"
        else:
            stop_reason = "end_turn" if anthropic else "stop"
        pieces = [text[start : start + _CHUNK] for start in range(0, len(text), _CHUNK)]
        yield self._chunk(AIMessageChunk(content=""), response_id, first=True)
        for piece in pieces:
            yield self._chunk(AIMessageChunk(content=piece), response_id, first=False)
        yield self._last(stop_reason, response_id, words, len(pieces))

    def _records(
        self, asked: str, response_id: str, words: int, *, anthropic: bool, digest: str
    ) -> Iterator[ChatGenerationChunk]:
        """The structured answer of a records step (Story 4.2): one call of `RECORDS_TOOL` (from Story 4.4 with its
        proposals), or a refusal's or a truncation's stop with no call."""
        found = {"records": fake_records(asked), "proposals": fake_proposals(asked)}
        yield from self._structured(RECORDS_TOOL, found, asked, response_id, words, anthropic=anthropic, digest=digest)

    def _summary(
        self, whole: str, response_id: str, words: int, *, anthropic: bool, digest: str
    ) -> Iterator[ChatGenerationChunk]:
        """The structured answer of a conversation summary (contract 1.37.0): one call of `SUMMARY_TOOL`, or what a
        turn's `fake:summary-…` directive asks for (an outage, a refusal's or a truncation's stop)."""
        if SUMMARY_OUTAGE in whole:
            raise ModelConnectionError("fake outage")
        stops = "".join(
            stop for mark, stop in ((SUMMARY_REFUSAL, REFUSAL), (SUMMARY_TRUNCATED, TRUNCATED)) if mark in whole
        )
        found = fake_summary(whole)
        yield from self._structured(SUMMARY_TOOL, found, stops, response_id, words, anthropic=anthropic, digest=digest)

    def _structured(
        self,
        tool: str,
        answer: Mapping[str, Any],
        asked: str,
        response_id: str,
        words: int,
        *,
        anthropic: bool,
        digest: str,
    ) -> Iterator[ChatGenerationChunk]:
        """A structured answer: one call of `tool` with `answer` as its arguments, or a refusal's or a truncation's
        stop with no call."""
        if REFUSAL in asked:
            yield self._chunk(AIMessageChunk(content=""), response_id, first=True)
            yield self._last("refusal" if anthropic else "content_filter", response_id, words, 0)
            return
        if TRUNCATED in asked:
            yield self._chunk(AIMessageChunk(content=""), response_id, first=True)
            yield self._last("max_tokens" if anthropic else "length", response_id, words, 1)
            return
        args = json.dumps(answer, ensure_ascii=False)
        call = tool_call_chunk(name=tool, args=args, id=f"call_fake{digest[:12]}", index=0)
        yield self._chunk(AIMessageChunk(content="", tool_call_chunks=[call]), response_id, first=True)
        yield self._last("tool_use" if anthropic else "tool_calls", response_id, words, 1)

    def _chunk(self, message: AIMessageChunk, response_id: str, *, first: bool) -> ChatGenerationChunk:
        if self.provider != ANTHROPIC:
            message.response_metadata.update({"id": response_id, "model_provider": "openai"})
        elif first:
            message.response_metadata.update({"id": response_id, "model_name": self.model_id})
        return ChatGenerationChunk(message=message)

    def _last(self, stop_reason: str, response_id: str, words: int, pieces: int) -> ChatGenerationChunk:
        if self.provider == ANTHROPIC:
            message = AIMessageChunk(
                content="",
                response_metadata={"stop_reason": stop_reason, "stop_sequence": None},
                usage_metadata={
                    "input_tokens": words,
                    "output_tokens": pieces,
                    "total_tokens": words + pieces,
                    "input_token_details": {"cache_read": 0, "cache_creation": 0},
                },
            )
            return ChatGenerationChunk(message=message)
        message = AIMessageChunk(
            content="",
            response_metadata={"finish_reason": stop_reason, "model_name": self.model_id},
            usage_metadata={
                "input_tokens": words,
                "output_tokens": pieces,
                "total_tokens": words + pieces,
                "input_token_details": {"cache_read": 0},
                "output_token_details": {"reasoning": 0},
            },
        )
        return self._chunk(message, response_id, first=False)
