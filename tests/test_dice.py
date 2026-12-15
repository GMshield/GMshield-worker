"""Dice in an answer or a draft (`gmshield_worker.dice`): the worker rolls, never the model.

The formulas read and refused are the matrix of the frontend's `test/dice.test.ts` and the backend's
`DiceFormulaTest`: the three read the same. Then the marker in the stream (`CitationMarkers`), whatever the chunks, and
a whole answer and a whole draft against the backend's stand-in, with the mark that keeps a roll from being hidden."""

from __future__ import annotations

import dataclasses
import re
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from gmshield_worker import dice
from gmshield_worker.lanes import answer, draft
from gmshield_worker.lanes.plan import SearchPlan
from gmshield_worker.models.fake import FakeChatModel
from gmshield_worker.models.output import CitationMarkers, TextDelta, summed
from tests.conftest import StandIn, log_lines
from tests.test_answer import claimed, ended_line, every_event, handler, run
from tests.test_draft import claimed as claimed_draft
from tests.test_search import Library, library

NO_SOURCES: list[dict[str, Any]] = []


@pytest.fixture(scope="module")
def lib() -> Library:
    return library()


@pytest.mark.parametrize(
    ("text", "normalised"),
    [
        ("d20", "1d20"),
        ("2d6+3", "2d6+3"),
        ("1d8-2", "1d8-2"),
        (" 2D6 + 3 ", "2d6+3"),
        ("1d8+2d6-1", "1d8+2d6-1"),
        ("100d6", "100d6"),
        ("1d6+1000", "1d6+1000"),
        ("1d6+0", "1d6+0"),
        ("3+1d6", "3+1d6"),
        ("2d6-1d4", "2d6-1d4"),
        ("60d6+40d4", "60d6+40d4"),
        ("1d6+2+3", "1d6+2+3"),
        ("d2", "1d2"),
        ("1d1000", "1d1000"),
        (" 2D12 + 5 + 4d6 + 1d8 + 1d6 ", "2d12+5+4d6+1d8+1d6"),
        ("2d6*3", "2d6*3"),
        ("d8*2+3", "1d8*2+3"),
        ("1d4*1d6", "1d4*1d6"),
        ("2d6*3*2-1d4*2+5", "2d6*3*2-1d4*2+5"),
        ("2d6*0", "2d6*0"),
        ("3*4+1d6", "3*4+1d6"),
        ("100d1000*1000*10", "100d1000*1000*10"),
        ("\t2d6\n-\t1 ", "2d6-1"),
        # JavaScript's white space holds the no-break space and U+FEFF, not U+0085.
        ("\u00a02d6\ufeff+\u20033\u3000", "2d6+3"),
    ],
)
def test_it_reads_what_the_dice_roller_reads(text: str, normalised: str) -> None:
    terms = dice.parse(text)
    assert terms is not None
    assert dice.normalised(terms) == normalised


@pytest.mark.parametrize(
    "text",
    [
        *("1d1", "1d0", "1d1001", "1d03", "abc", "", "   ", "60d6+41d4", "101d6", "0d6", "+2d6", "-2d6", "2d6+", "3"),
        *("3+4", "2d", "d", "2d6++3", "2d6+3d", "2d6*", "*2d6", "2d6**3", "2d6*+3", "2d6*-3", "3*4", "2d6x3"),
        *("2d6\u00d73", "2d6/2", "(2d6+3)*2", "2d6*1001", "2d6* 1 0", "100d1000*1000*11", "1d6+1000*1000*1000"),
        *("1d6+1000*1000*500+1000*1000*500", "2d6+1001", "02d6", "2d06", "2d6+03", "1d20d6", "2x6", "1e2d6"),
        *("2d6 3", "\uff11d6", "1d10 0", "1 2d6", "2d6+1 0", "1 d12", "1d 12", "\t1 d 12\n", "2 d6", "2d 6+3"),
        "2d6\u0085",
        # Dice kept: at least one, at most those rolled, with nothing between the parts.
        *("4d6kh0", "4d6kh5", "4d6k", "4d6kx3", "4d6kh", "4d6 kh3", "4d6kh03", "kh3", "4d6dl1", "4kh3", "4d6kh3kh2"),
    ],
)
def test_it_refuses_what_the_dice_roller_refuses_and_rolls_nothing_for_it(text: str) -> None:
    assert dice.parse(text) is None
    if text not in SUMMED:
        assert dice.rolled(text, lambda _sides: pytest.fail("nothing is drawn")) is None


# Past the dice roller's hundred dice, the chat still rolls, and shows the total alone.
SUMMED = ("60d6+41d4", "101d6")


@pytest.mark.parametrize(
    ("formula", "shown"),
    [
        ("500d6", "500d6 = 1000"),
        ("1000d6", "1000d6 = 2000"),
        ("101d6*2 - 1", "101d6*2-1 = 403"),
        ("60d6+41d4", "60d6+41d4 = 202"),
        ("100d6kh100", "100d6 (" + ", ".join(["2"] * 100) + ") = 200"),
        ("1001d6", None),
        ("600d6+401d6", None),
        ("9999d6", None),
        # A die that does not count would be hidden in a total alone.
        ("101d6kh99", None),
    ],
)
def test_hundreds_of_dice_are_rolled_and_only_their_total_is_shown(formula: str, shown: str | None) -> None:
    assert dice.rolled(formula, lambda _sides: 1) == shown


@pytest.mark.parametrize(
    ("formula", "draws", "shown"),
    [
        ("1d20", [13], "1d20 = 13"),
        ("d20 + 2", [13], "1d20+2 (13) = 15"),
        ("2d6+3", [4, 5], "2d6+3 (4, 5) = 12"),
        ("2d6", [4, 5], "2d6 (4, 5) = 9"),
        ("1d8+2d6", [5, 3, 4], "1d8+2d6 (1d8: 5 · 2d6: 3, 4) = 12"),
        ("2d6*3-1d4*2+5", [1, 2, 4], "2d6*3-1d4*2+5 (2d6: 1, 2 · 1d4: 4) = 6"),
        ("1d4-10", [1], "1d4-10 (1) = -9"),
        # The case of 2026-12-14: the lowest die was added too, 12 for 10.
        ("4d6kh3", [3, 2, 2, 5], "4d6 (3, 2, 2, 5 → 3, 2, 5) = 10"),
        ("4D6K3", [1, 6, 6, 6], "4d6 (1, 6, 6, 6 → 6, 6, 6) = 18"),
        ("2d20kh1 + 5", [4, 17], "2d20+5 (4, 17 → 17) = 22"),
        ("2d20kl1+5", [4, 17], "2d20+5 (4, 17 → 4) = 9"),
        ("3d6kl2", [2, 2, 2], "3d6 (2, 2, 2 → 2, 2) = 4"),
        ("4d6kh4", [3, 2, 2, 5], "4d6 (3, 2, 2, 5) = 12"),
        ("1d20kh1", [13], "1d20 = 13"),
        ("1d4+4d6kh3*2", [1, 1, 2, 3, 4], "1d4+4d6*2 (1d4: 1 · 4d6: 1, 2, 3, 4 → 2, 3, 4) = 19"),
    ],
)
def test_a_roll_shows_its_formula_each_die_and_the_total(formula: str, draws: list[int], shown: str) -> None:
    left = iter(draws)
    assert dice.rolled(formula, lambda _sides: next(left) - 1) == shown
    assert next(left, None) is None


def test_each_die_is_drawn_among_its_own_sides_and_gives_every_face() -> None:
    asked: list[int] = []

    def highest(sides: int) -> int:
        asked.append(sides)
        return sides - 1

    assert dice.rolled("2d6+1d20", highest) == "2d6+1d20 (2d6: 6, 6 · 1d20: 20) = 32"
    assert asked == [6, 6, 20]
    faces = {int(str(dice.rolled("1d4")).rpartition(" = ")[2]) for _ in range(400)}
    assert faces == {1, 2, 3, 4}


# ---- the marker in the stream


def shown(text: str, cuts: tuple[int, ...] = (), **options: Any) -> tuple[str, int]:
    markers = CitationMarkers(**options)
    events = []
    for start, end in zip((0, *cuts), (*cuts, len(text)), strict=True):
        events += markers.feed(text[start:end])
    events += markers.flush()
    said = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert markers.offset == len(said)
    return said, markers.rolls


def test_the_marker_becomes_its_roll_once_however_the_stream_is_cut() -> None:
    text = "Goblin 1: [[roll:1d20 + 2]], goblin 2: [[ROLL:1d20]]. [[roll:destreza]] [[roll:]] [[x y]]"
    expected = "Goblin 1: <1d20 + 2>, goblin 2: <1d20>. <destreza> [[roll:]] [[x y]]"
    for first in range(len(text) + 1):
        for second in (first, min(first + 7, len(text))):
            assert shown(text, (first, second), roll=lambda formula: f"<{formula}>") == (expected, 3)


def test_a_formula_nothing_is_rolled_for_stays_as_text_and_is_no_roll() -> None:
    # A formula past the limits was shown under a line that said the application had rolled it (2026-12-14).
    assert shown("Dano: [[roll:5000d6]]", roll=dice.rolled) == ("Dano: 5000d6", 0)
    text, rolls = shown("[[roll:5000d6]] [[roll:1d4]]", roll=dice.rolled)
    assert re.fullmatch(r"5000d6 1d4 = [1-4]", text) is not None
    assert rolls == 1


def test_without_a_roll_the_marker_is_text_and_one_that_never_closes_rolls_nothing() -> None:
    assert shown("a [[roll:1d20]] b") == ("a [[roll:1d20]] b", 0)
    assert shown("a [[roll:1d20", roll=dice.rolled) == ("a [[roll:1d20", 0)


# ---- sums: the worker works out a number the model names the parts of (QA of 2026-12-15)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8+3+2", "13"),
        (" 10 + 7 ", "17"),
        ("10+2+4*(6+2)", "44"),
        ("2*3*4", "24"),
        ("0", "0"),
        # A bonus keeps its sign, from a first number written with one (+ or -).
        ("+3+2", "+5"),
        ("+1-2", "-1"),
        ("+0", "+0"),
        ("+(3+2)", "+5"),
        ("-2+5", "+3"),
        ("-1+2", "+1"),
        ("-3+2", "-1"),
        # The minus signs a model writes besides the hyphen-minus.
        ("\u22121+2", "+1"),
        ("8 \u2013 1", "7"),
    ],
)
def test_a_sum_is_worked_out_as_arithmetic_reads_it(text: str, expected: str) -> None:
    assert summed(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "+", "1+", "()", "8 + mod", "3d6", "2**8", "1/2", "12345+1", "9999*9999*9999", "1e3", "__import__", "1;2"],
)
def test_anything_but_a_sum_of_whole_numbers_is_no_sum(text: str) -> None:
    assert summed(text) is None


def test_the_sum_marker_becomes_its_result_however_the_stream_is_cut() -> None:
    text = "PV: [[sum:8+2]], CD [[SUM: 8 + 3 + 2 ]], ataque [[sum:+3+2]]; [[sum:8 + mod]] [[sum:]]"
    expected = "PV: 10, CD 13, ataque +5; 8 + mod [[sum:]]"
    for first in range(len(text) + 1):
        for second in (first, min(first + 5, len(text))):
            assert shown(text, (first, second)) == (expected, 0)


def test_a_sum_that_never_closes_is_text() -> None:
    assert shown("PV: [[sum:8+2") == ("PV: [[sum:8+2", 0)


# ---- a whole answer, a whole draft


def writing(text: str) -> type[FakeChatModel]:
    class Writing(FakeChatModel):
        """Writes `text`, a few characters at a time, and keeps the messages it was given."""

        def _stream(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
            seen.append(list(messages))
            for start in range(0, len(text), 5):
                yield ChatGenerationChunk(message=AIMessageChunk(content=text[start : start + 5]))

    return Writing


seen: list[list[BaseMessage]] = []


@pytest.mark.parametrize("rolls", [True, None])
def test_an_answer_that_only_rolls_shows_the_workers_roll_and_is_not_silent_for_a_backend_that_takes_the_word(
    stand_in: StandIn,
    lib: Library,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rolls: bool | None,
) -> None:
    seen.clear()
    model = writing("Iniciativa: [[roll:1d20+2]] [[tier:roll]]")
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))
    job = claimed(stand_in, "role 1d20+2 de iniciativa", NO_SOURCES)
    if rolls is not None:
        job.input["rolls"] = stand_in.jobs[str(job.job_id)].input["rolls"] = rolls

    assert run(stand_in, lib, job).outcome == "done"

    events = every_event(stand_in, job)
    text = "".join(event["text"] for event in events if event["type"] == "delta")
    read = re.fullmatch(r"Iniciativa: 1d20\+2 \((\d+)\) = (\d+) ", text)
    assert read is not None, text
    assert 1 <= int(read[1]) <= 20
    assert int(read[2]) == int(read[1]) + 2
    # One call, with no tool: the model wrote the formula and never saw the result.
    assert len(seen) == 1
    tiers = [event for event in events if event["type"] == "tier"]
    # A backend before 1.40.0 refuses the word, so it is never sent one.
    assert tiers == ([{"type": "tier", "tier": "roll", "offset": 0}] if rolls else [])
    assert stand_in.silent(str(job.job_id)) is (not rolls)
    logged = capsys.readouterr().out
    assert ended_line(logged)["rolls"] == 1
    assert read[0].strip() not in logged


def test_a_draft_rolls_too_and_an_answer_with_no_roll_has_no_mark(
    stand_in: StandIn, lib: Library, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(dice, "rolled", lambda formula: f"<{formula}>")
    model = writing("## Goblin\n\n- Pontos de vida: [[roll:3d6]]")
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))
    base = handler(stand_in, lib)
    job = claimed_draft(stand_in, "crie um goblin e role os pontos de vida dele", NO_SOURCES)
    job.input["rolls"] = stand_in.jobs[str(job.job_id)].input["rolls"] = True
    drafted = draft.DraftJob(base.api, base.embedder, base.stores, base.keys)(job, threading.Event())

    assert drafted.outcome == "done"
    events = every_event(stand_in, job)
    said = "".join(event["text"] for event in events if event["type"] == "delta")
    assert said == "## Goblin\n\n- Pontos de vida: <3d6>"
    assert [event["tier"] for event in events if event["type"] == "tier"] == ["roll"]

    plain = claimed(stand_in, "oi", NO_SOURCES)
    plain.input["rolls"] = stand_in.jobs[str(plain.job_id)].input["rolls"] = True
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: FakeChatModel(provider=choice.provider))
    assert run(stand_in, lib, plain).outcome == "done"
    assert not [event for event in every_event(stand_in, plain) if event["type"] == "tier"]
    ended = [line["rolls"] for line in log_lines(capsys.readouterr().out) if line["event"] == "answer.ended"]
    assert ended == [1, 0]


def test_a_draft_shows_the_result_of_each_sum_and_no_roll_mark(
    stand_in: StandIn, lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = writing("## Teodoro\n\n- Pontos de vida: [[sum:8+2]]\n- CD: [[sum:8+3+2]]\n- Ataque: [[sum:+2+2]]")
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))
    base = handler(stand_in, lib)
    job = claimed_draft(stand_in, "crie um clérigo de nível 1 chamado Teodoro", NO_SOURCES)
    job.input["rolls"] = stand_in.jobs[str(job.job_id)].input["rolls"] = True
    drafted = draft.DraftJob(base.api, base.embedder, base.stores, base.keys)(job, threading.Event())

    assert drafted.outcome == "done"
    events = every_event(stand_in, job)
    said = "".join(event["text"] for event in events if event["type"] == "delta")
    assert said == "## Teodoro\n\n- Pontos de vida: 10\n- CD: 13\n- Ataque: +4"
    assert not [event for event in events if event["type"] == "tier"]


def test_a_draft_names_the_parts_of_each_sum_and_builds_on_dice_it_was_shown() -> None:
    assert draft.DRAFT_PROMPT.count(draft.SUM_RULE) == 1
    for said in (
        "as [[sum:<its parts>]]",
        "The application writes the result in its place, so write neither the parts nor a result beside it",
        "Never leave such a number out",
        "[[sum:-1+2]] when that number is negative",
        "A list of values that the draft gives (a character's skills, resistances or attacks, for example)",
        "give each item its own value, as a sum where it is worked out",
        "never join names under one value that they do not all have, and never leave a value for the GM",
    ):
        assert said in draft.SUM_RULE, said
    assert "When the results are values that the reply goes on to use" in answer.TRAY_RULE
    assert "they are known, so nothing waits for them" in answer.TRAY_RULE
    # Six attributes of four dice each.
    assert dice.TRAY_DICE >= 6 * 4


@pytest.mark.parametrize("prompt", [answer.SYSTEM_PROMPT, draft.DRAFT_PROMPT])
def test_the_prompts_leave_every_roll_to_the_application(prompt: str) -> None:
    assert prompt.count(answer.DICE_RULE) == 1
    for rule in (
        "You never roll dice and never make up a result: the application rolls for you",
        "write [[roll:<formula>]] where the result belongs",
        "never write a number as if it were one",
        "Write the marker only when the request asks for a roll",
        "use its result and do not roll again",
        "When only some of the dice count, write right after them kh and how many of the highest to keep",
        "One marker rolls at most 1000 dice",
        "When you roll an attack and its damage and the sources give a rule for a critical hit, add a line that says "
        "which die results make one and what to add then, with the extra dice already rolled in a marker of their own",
    ):
        assert rule in answer.DICE_RULE, rule
    assert prompt.split(answer.DICE_RULE)[1][0].isupper()
    # Its examples are formulas that read, and its limit is the one the code holds.
    examples = re.findall(r"\[\[roll:([^\]<]+)\]\]", answer.DICE_RULE)
    assert examples == ["2d6+1", "4d6kh3"]
    assert all(dice.parse(example) is not None for example in examples)
    assert dice.SUMMED_DICE == 1000


def test_a_tray_hands_its_dice_over_in_order_and_rolls_the_rest() -> None:
    drawn: list[int] = []

    def draw(sides: int) -> int:
        drawn.append(sides)
        return len(drawn) % sides

    tray = dice.Tray(draw)
    assert set(tray.dice) == set(dice.TRAY_SIDES)
    assert all(len(values) == dice.TRAY_DICE for values in tray.dice.values())
    assert all(1 <= value <= sides for sides, values in tray.dice.items() for value in values)
    sixes = tray.dice[6]
    rolled = len(drawn)
    assert tray.rolled("2d6+1") == f"2d6+1 ({sixes[0]}, {sixes[1]}) = {sixes[0] + sixes[1] + 1}"
    assert tray.rolled("1d6") == f"1d6 = {sixes[2]}"
    assert tray.rolled("1d100") == f"1d100 = {tray.dice[100][0]}"
    assert len(drawn) == rolled
    # A die the tray does not hold, and more than it holds, are rolled then.
    assert tray.rolled("1d7") is not None
    assert tray.rolled(f"{dice.TRAY_DICE}d8") is not None
    assert tray.rolled("1d8") is not None
    assert drawn[rolled:] == [7, 8]
    assert tray.rolled("no dice") is None


@pytest.mark.parametrize("reads", [True, False])
def test_the_model_sees_the_dice_only_of_a_roll_it_must_read_in_a_table(
    stand_in: StandIn, lib: Library, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reads: bool
) -> None:
    seen.clear()
    model = writing("Saiu [[roll:1d100]]: um sino.")
    monkeypatch.setattr(answer, "chat_model", lambda choice, keys, **_options: model(provider=choice.provider))
    job = claimed(stand_in, "role na tabela de bugigangas", NO_SOURCES)
    job.input["rolls"] = stand_in.jobs[str(job.job_id)].input["rolls"] = True
    handler_ = dataclasses.replace(handler(stand_in, lib), plan=SearchPlan(reads_roll=reads))

    assert handler_(job, threading.Event()).outcome == "done"

    (messages,) = seen
    system, user = (str(message.content) for message in messages)
    text = "".join(event["text"] for event in every_event(stand_in, job) if event["type"] == "delta")
    shown = re.fullmatch(r"Saiu 1d100 = (\d+): um sino\.", text)
    assert shown is not None, text
    assert (answer.TRAY_RULE in system) is reads
    line = re.search(r'<dice die="d100">(\d+), ', user)
    assert (line is not None) is reads
    if line is not None:
        # What the GM reads is the die the model was shown, and no line holds it.
        assert line[1] == shown[1]
        assert answer.TRAY_LABEL in user
    assert "<dice" not in capsys.readouterr().out
