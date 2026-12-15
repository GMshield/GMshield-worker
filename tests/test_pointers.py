"""Where a book points the reader to (`lanes.pointers`): the titles read in what a search found, then the passes an
answer and a draft give them."""

from __future__ import annotations

from typing import Any

import pytest

from gmshield_worker.backend.client import JobsApi
from gmshield_worker.lanes import answer, draft, plan
from gmshield_worker.lanes.pointers import (
    beside,
    choices,
    chosen,
    entries,
    listed,
    opens,
    own_entry,
    pointed,
    same_name,
    stepped,
)
from gmshield_worker.log import TraceLog
from gmshield_worker.retrieval import embedding, search
from tests.conftest import StandIn
from tests.test_answer import FAKE, claimed
from tests.test_search import CREDENTIAL, library, local

GRAPPLING = (
    "Grappling A creature can grapple another creature. Characters typically grapple by using an Unarmed Strike. "
    "However a grapple is initiated, it follows these rules. See also “Unarmed Strike” and “Grappled.” One Grapple "
    "per Hand."
)
CRIMINAL = (
    "Criminal Ability Scores: Dexterity, Constitution, Intelligence Feat: Alert (see “Feats”) Skill Proficiencies: "
    "Sleight of Hand and Stealth"
)


def passage(text: str, *path: str) -> search.Handed:
    return search.Handed(f"id-{text[:20]}", "system", 1, text, list(path))


def test_an_entry_about_what_was_asked_points_to_the_entries_it_names() -> None:
    found = [passage(GRAPPLING, "Rules Glossary", "Grappling")]
    assert pointed(found, ["Grapple"], 4) == ("Unarmed Strike", "Grappled")
    assert pointed(found, ["Grapple"], 1) == ("Unarmed Strike",)
    # An entry about something else points nowhere: a glossary names dozens of others.
    assert pointed(found, ["Fireball"], 4) == pointed(found, [], 4) == ()
    # An entry the turn already holds is not searched again.
    held = passage("While you have the Grappled condition", "Rules Glossary", "Grappled [Condition]")
    assert pointed([*found, held], ["Grapple"], 4) == ("Unarmed Strike",)


@pytest.mark.parametrize(
    ("text", "titles"),
    [
        ('Regra do agarrar. Veja também "Ataque Desarmado" e "Agarrado".', ("Ataque Desarmado", "Agarrado")),
        ("Regra do agarrar (ver «Combate»).", ("Combate",)),
        ("Regra do agarrar. See also “Swimming,” “Speed” or “Flying.”", ("Swimming", "Speed", "Flying")),
        # Of a chapter and its part, the part.
        ("Regra do agarrar. See also “Playing the Game” (“Exploration”).", ("Exploration",)),
        # The line breaks of a page are white space.
        ("Regra do agarrar. See also\n“Unarmed\nStrike.”", ("Unarmed Strike",)),
        ("Regra do agarrar. See the next page, “Unarmed Strike”.", ()),
        ("Regra do agarrar. They oversee “the pit”; see page 4.", ()),
        (f"Regra do agarrar. See “{'x' * 61}”.", ()),
        ("Regra do agarrar. See “Unarmed Strike” and “UNARMED STRIKE.”", ("Unarmed Strike",)),
    ],
)
def test_the_quoted_titles_after_see_are_read_in_both_languages(text: str, titles: tuple[str, ...]) -> None:
    assert pointed([passage(text, "Regras", "Agarrar")], ["agarrar"], 4) == titles


@pytest.mark.parametrize(
    ("text", "titles"),
    [
        (CRIMINAL, ("Alert",)),
        ("Feat: Magic Initiate (Cleric) (see “Feats”)", ("Magic Initiate",)),
        ("Talento: Alerta (veja “Talentos”)", ("Alerta",)),
        # A sentence that ends in a pointer is no title.
        ("Level 19: You gain an Epic Boon feat or another feat of your choice (see “Feats”)", ()),
        ("Effect: the target is stunned (see “Rules Glossary”)", ()),
        ("You gain a Fighting Style feat (see “Feats”)", ()),
        ("(see “Feats”)", ()),
        ("Feat: (see “Feats”)", ()),
    ],
)
def test_a_label_gives_the_title_and_not_its_chapter(text: str, titles: tuple[str, ...]) -> None:
    assert pointed([passage(text, "Origins", "Criminal")], [], 4) == titles


def test_a_chapter_the_passages_come_from_is_no_entry_to_search() -> None:
    found = [passage("Grapple. See also “Equipment” and “Speed.”", "Equipment", "Nets")]
    assert pointed(found, ["grapple"], 4) == ("Speed",)


def test_only_a_titles_own_entry_is_brought() -> None:
    assert own_entry(passage("x", "Feats", "Origin Feats", "Alert"), "Alert")
    assert not own_entry(passage("Alert", "Feats", "Alert", "Other"), "Alert")
    assert not own_entry(passage("Alert"), "Alert")
    fits = answer.pointer_pass("Alert").deeper
    assert fits is not None
    assert (fits.sure, fits.most) == (0, answer.NAME_PASSAGES)
    assert fits.fits(passage("x", "Alert")) and not fits.fits(passage("Alert", "Criminal"))


@pytest.mark.parametrize("kind", ["question", "draft"])
def test_what_the_searches_found_points_to_is_searched_last(
    stand_in: StandIn, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    tried: list[str] = []

    def guidance(_job: Any, _checked: Any, query: str, found: search.Sources, **options: Any) -> search.Sources:
        tried.append(query)
        assert options["deeper"] is not None or query in draft.GUIDANCE_QUERIES
        # The name's own search brings a background, which names its feat.
        more = [passage(CRIMINAL, "Origins", "Criminal")] if query == "Grapple" else []
        return search.Sources([*found.passages, *more], found.records)

    first = search.Sources([passage(GRAPPLING, "Rules Glossary", "Grappling")])
    monkeypatch.setattr(search, "find_sources", lambda *_a, **_k: first)
    monkeypatch.setattr(search, "find_guidance", guidance)
    job = claimed(stand_in, "Como agarrar?", [])
    made = draft.DraftJob if kind == "draft" else answer.AnswerJob
    handler = made(
        JobsApi(stand_in.url, CREDENTIAL),
        embedding.Embedder("http://stand-in-ollama:11434"),
        lambda: local(library().spy),
        FAKE,
        plan=plan.SearchPlan(names=("Grapple",)),
    )

    handler.sources(job, search.question_input(job.input), TraceLog("test", job.trace_id))

    fixed = list(draft.GUIDANCE_QUERIES) if kind == "draft" else []
    # A question is also searched again in the section of what it found (`answer.section_pass`).
    again = [answer.section_pass("Como agarrar?", ["Rules Glossary", "Grappling"]).query] if kind == "question" else []
    assert tried == [*fixed, "Grapple", *again, "Alert", "Unarmed Strike", "Grappled"]


# Three games' tables of steps: a class by level, a guild rank by renown, a circle of magic.
CLERIC = (
    "Cleric Features\nLevel | Proficiency Bonus | Class Features | Cantrips\n"
    "1 | +2 | Spellcasting, Divine Order | 3\n2 | +2 | Channel Divinity | 3\n3 | +2 | Cleric Subclass | 3\n"
    "4 | +2 | Channel Divinity | 4\n9 | +4 | — | 4"
)
RANKS = "Postos\nPosto | Vantagem\n1º | Rede de Informantes\n2º | Passe Livre; Cofre da Guilda\n3º | Voz no Conselho"
CIRCLES = "1 | Breath of Ash\n2 | Breath of Glass\n3 | Breath of Stars (see “Breaths”)"


def test_a_table_of_steps_lists_the_parts_of_a_named_entry_in_any_game() -> None:
    cleric = passage(CLERIC, "Classes", "Cleric", "Cleric Features")
    ranks = passage(RANKS, "Facções", "Guilda das Sombras", "Postos")
    circles = passage(CIRCLES, "Orders", "Ember Order")
    assert listed([cleric], ["Cleric"], 12) == (
        ("Cleric", ("Spellcasting", "Divine Order", "Channel Divinity", "Cleric Subclass")),
    )
    assert listed([ranks], ["guilda das sombras"], 12) == (
        ("guilda das sombras", ("Rede de Informantes", "Passe Livre", "Cofre da Guilda", "Voz no Conselho")),
    )
    assert listed([cleric, ranks, circles], ["Cleric", "Guilda das Sombras", "Ember Order"], 5) == (
        ("Cleric", ("Spellcasting", "Divine Order", "Channel Divinity", "Cleric Subclass")),
        ("Guilda das Sombras", ("Rede de Informantes",)),
    )
    # An entry nobody named is not read, and one the turn holds under that name is not asked for again.
    assert listed([cleric], ["Wizard"], 12) == listed([cleric], [], 12) == ()
    held = passage("You have learned to cast spells.", "Classes", "Cleric", "Level 1: Spellcasting")
    other = passage("You can channel divine energy.", "Classes", "Paladin", "Level 3: Channel Divinity")
    assert listed([cleric, held, other], ["Cleric"], 12) == (
        ("Cleric", ("Divine Order", "Channel Divinity", "Cleric Subclass")),
    )


@pytest.mark.parametrize(
    "text",
    [
        # Labels and values, rows that do not rise, too few rows, dice and amounts, prose.
        "Hit Point Die | D8\nArmor Training | Light armor\nSkills | History",
        "2 | Second\n1 | First\n3 | Third",
        "1 | First\n2 | Second",
        "1 | 2d6\n2 | 10 GP\n3 | +3",
        "1 | you find nothing\n2 | you find a door\n3 | you find a key",
        "1 First\n2 Second\n3 Third",
    ],
)
def test_no_other_table_is_one_of_steps(text: str) -> None:
    assert listed([passage(text, "Classes", "Cleric")], ["Cleric"], 12) == ()


def test_the_titles_of_a_cell_are_split_whatever_space_is_around_them() -> None:
    gap = " " * 5000
    text = f"1 | Ritual Adept ,\tArcane Recovery\n2 | Scholar;{gap}Field Study\n3 | Deep{gap}/ Wide"
    assert listed([passage(text, "Classes", "Cleric")], ["Cleric"], 12) == (
        ("Cleric", ("Ritual Adept", "Arcane Recovery", "Scholar", "Field Study", "Deep", "Wide")),
    )


def test_a_draft_searches_what_the_table_of_a_named_entry_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [passage(CLERIC, "Classes", "Cleric", "Cleric Features")]
    asked: list[answer.Pass] = []
    monkeypatch.setattr(draft.DraftJob, "first_sources", lambda *_args: search.Sources(found))

    def further(_self: Any, _job: Any, _checked: Any, held: Any, passes: Any, _log: Any, *, seconds: float) -> Any:
        assert seconds > 0
        asked.extend(passes)
        return held

    monkeypatch.setattr(draft.DraftJob, "further", further)
    job: Any = draft.DraftJob.__new__(draft.DraftJob)
    job.plan = plan.SearchPlan(("Cleric",))
    none: Any = None
    job.sources(none, none, none)
    (rules,) = [item for item in asked if item.query.startswith("Spellcasting, ")]
    assert rules.query == "Spellcasting, Divine Order, Channel Divinity, Cleric Subclass"
    assert rules.deeper is not None
    assert (rules.deeper.sure, rules.deeper.most) == (0, 4)
    # A rule of the same name, wherever the book keeps it, and never another option's part of that name.
    assert rules.deeper.fits(passage("x", "Rules Glossary", "Channel Divinity"))
    # Another class's part has the same name in a book that does not write the level before it.
    assert not rules.deeper.fits(passage("x", "Classes", "Paladin", "Channel Divinity"))
    assert not rules.deeper.fits(passage("x", "Classes", "Cleric", "Channel Divinity"))
    assert not rules.deeper.fits(passage("x", "Classes", "Paladin", "Level 3: Channel Divinity"))
    (one,) = [item for item in asked if item.query.startswith("Cleric: S")]
    assert one.query == "Cleric: Spellcasting, Divine Order, Channel Divinity, Cleric Subclass"
    assert one.deeper is not None
    assert one.deeper.fits(passage("x", "Classes", "Cleric", "Level 2: Channel Divinity"))
    assert not one.deeper.fits(passage("x", "Classes", "Paladin", "Level 3: Channel Divinity"))
    assert not one.deeper.fits(passage("x", "Classes", "Cleric", "Level 5: Sear Undead"))


def test_every_title_of_a_named_entrys_steps_is_given_held_or_not() -> None:
    cleric = passage(CLERIC, "Classes", "Cleric", "Cleric Features")
    held = passage("You have learned to cast spells.", "Classes", "Cleric", "Level 1: Spellcasting")
    assert stepped([cleric, held], ["Cleric"], 12) == (
        "Spellcasting",
        "Divine Order",
        "Channel Divinity",
        "Cleric Subclass",
    )
    assert stepped([cleric, held], ["Cleric"], 2) == ("Spellcasting", "Divine Order")
    assert stepped([cleric], ["Wizard"], 12) == stepped([cleric], [], 12) == ()


def test_an_entry_has_a_name_when_its_own_title_is_just_that() -> None:
    assert same_name(passage("x", "Rules Glossary", "Expertise"), "expertise")
    assert same_name(passage("x", "Rules Glossary", "Prone [Condition]"), "Prone")
    assert not same_name(passage("x", "Classes", "Rogue", "Level 1: Expertise"), "Expertise")
    assert not same_name(passage("x", "Expertise", "Notes"), "Expertise")
    assert not same_name(passage("x"), "Expertise")


@pytest.mark.parametrize(
    ("title", "kind"),
    [
        ("Choose a Background", "background"),
        ("Step 1: Choose Class", "class"),
        ("Pick Your Playbook", "playbook"),
        ("Passo 2: Escolha uma Ocupação", "ocupacao"),
        ("Escolha os seus Talentos", "talentos"),
        ("2. Choose a Class", "class"),
        ("Step 2. Choose a Class", "class"),
        ("Etapa 3 \u2013 Escolha sua Origem", "origem"),
        ("4) Pick an Ancestry", "ancestry"),
        ("Choose", ""),
        ("Chosen Ones", ""),
        ("Background", ""),
        ("How the players choose a background", ""),
        ("Choose a place where the whole party may rest", ""),
    ],
)
def test_the_title_of_a_choice_says_what_is_chosen(title: str, kind: str) -> None:
    assert chosen(passage("x", "Creation", title)) == kind
    assert chosen(passage("x")) == ""


# Two games' choices: the step that asks, and the table that names the options under the title of that kind of thing.
BACKGROUND = passage("Choose your character's background.", "Creation", "Choose a Background")
BACKGROUNDS = passage(
    "Ability | Background\nStrength | Soldier\nWisdom | Acolyte, Sage", "Creation", "Ability Scores and Backgrounds"
)
OCCUPATION = passage("Anote a ocupação.", "Criação", "Passo 2: Escolha uma Ocupação")
OCCUPATIONS = passage("Antiquário | 30-70\nJornalista | 9-30", "Criação", "Tabela de Ocupações e Renda")


def test_the_options_of_a_choice_are_read_in_the_column_that_names_them() -> None:
    ((kind, options),) = choices([BACKGROUND, BACKGROUNDS], 12)
    assert "backgrounds" in kind
    # The column of the backgrounds, not the one of the abilities, and no heading.
    assert options == ("Soldier", "Acolyte", "Sage")
    assert choices([BACKGROUND, BACKGROUNDS], 2)[0][1] == ("Soldier", "Acolyte")
    # The piece of the table after a page has no headings of its own.
    rest = passage("Charisma | Entertainer", *BACKGROUNDS.section_path)
    assert choices([BACKGROUND, BACKGROUNDS, rest], 12)[0][1] == ("Soldier", "Acolyte", "Sage", "Entertainer")
    # With no step that asks, or no table of that thing, there is nothing to look for.
    assert choices([BACKGROUNDS], 12) == choices([BACKGROUND], 12) == choices([], 12) == ()
    assert choices([OCCUPATION, BACKGROUNDS], 12) == ()
    # With no heading that names them, the first column.
    ((kind, options),) = choices([OCCUPATION, OCCUPATIONS], 12)
    assert kind[0] == "ocupacao"
    assert options == ("Antiquário", "Jornalista")


def test_the_other_columns_of_a_table_take_no_options_place() -> None:
    names = ("Antiquarian", "Artist", "Journalist", "Nurse")
    rows = "\n".join(f"{name} | Appraise, History, Library Use, Spot Hidden | 30" for name in names)
    table = passage(f"Occupation | Skills | Credit\n{rows}", "Creation", "Sample Occupations")
    step = passage("Pick one.", "Creation", "Step 3: Choose an Occupation")
    assert choices([step, table], 4)[0][1] == names


@pytest.mark.parametrize(
    ("step", "title"),
    [
        ("Choose an Ancestry", "Ancestries"),
        ("Choose a Class", "Classes"),
        ("Escolha os seus Talentos", "Talento"),
        ("Escolha uma Origem", "Origens"),
        ("Choose Feats", "Feat"),
    ],
)
def test_a_choice_and_its_table_may_say_one_thing_or_several(step: str, title: str) -> None:
    table = passage("Alfa | 1\nBeta | 2", "Creation", f"{title}")
    assert [options for _, options in choices([passage("x", "Creation", step), table], 12)] == [("Alfa", "Beta")]


def test_what_holds_a_named_entry_is_told_apart_from_the_rest_of_the_book() -> None:
    cleric = passage("x", "Core Rules", "Classes", "Cleric", "Cleric Features")
    assert beside([cleric], ["Cleric"]) == {"classes", "cleric"}
    assert beside([cleric], ["Wizard"]) == beside([passage("x", "Cleric")], ["Cleric"]) == frozenset()


def test_a_choice_the_turn_holds_an_option_of_is_not_searched() -> None:
    sage = passage("Feat: Magic Initiate", "Origins", "Character Backgrounds", "Sage")
    assert choices([BACKGROUND, BACKGROUNDS, sage], 12) == ()
    # A title that only begins like an option is no entry of it.
    parts = passage("Each one lists three.", "Origins", "Character Backgrounds", "Sage Advice")
    assert len(choices([BACKGROUND, BACKGROUNDS, parts], 12)) == 1


def test_a_draft_searches_the_options_of_an_open_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[answer.Pass] = []
    monkeypatch.setattr(
        draft.DraftJob, "first_sources", lambda *_args: search.Sources([BACKGROUND, BACKGROUNDS, OCCUPATION])
    )

    def further(_self: Any, _job: Any, _checked: Any, held: Any, passes: Any, _log: Any, *, seconds: float) -> Any:
        assert seconds > 0
        asked.extend(passes)
        return held

    monkeypatch.setattr(draft.DraftJob, "further", further)
    job: Any = draft.DraftJob.__new__(draft.DraftJob)
    job.plan = plan.SearchPlan()
    none: Any = None
    job.sources(none, none, none)
    (one,) = [item for item in asked if item.query.startswith("background: ")]
    assert one.deeper is not None
    assert one.deeper.sure == 0
    assert one.deeper.fits(passage("x", "Origins", "Character Backgrounds", "Soldier"))
    assert not one.deeper.fits(passage("x", "Monsters", "Soldier"))
    assert not one.deeper.fits(passage("x", "Origins", "Character Backgrounds", "Parts of a Background"))


def test_the_parts_of_what_the_request_names_are_searched_before_the_open_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    many = [
        item
        for kind in ("Origin", "Style", "Talent", "Language", "Faith")
        for item in (
            passage("Pick one.", "Creation", f"Choose a {kind}"),
            passage(f"{kind} | Cost\nAlfa{kind} | 1", "Creation", f"{kind}s"),
        )
    ]
    found = [*many, passage(CLERIC, "Classes", "Cleric", "Cleric Features")]
    groups: list[tuple[list[str], float]] = []
    monkeypatch.setattr(draft.DraftJob, "first_sources", lambda *_args: search.Sources(found))

    def further(_self: Any, _job: Any, _checked: Any, held: Any, passes: Any, _log: Any, *, seconds: float) -> Any:
        groups.append(([item.query for item in passes], seconds))
        return held

    monkeypatch.setattr(draft.DraftJob, "further", further)
    job: Any = draft.DraftJob.__new__(draft.DraftJob)
    job.plan = plan.SearchPlan(("Cleric",))
    none: Any = None
    job.sources(none, none, none)
    _, (parts, parts_seconds), (rest, rest_seconds), _ = groups
    # The opening of the named entry first, then what its table lists.
    assert parts == [
        f"Cleric: {answer.LEAD_QUERY}",
        "Cleric: Spellcasting, Divine Order, Channel Divinity, Cleric Subclass",
    ]
    # With a time of its own, and few choices: each is one more search.
    assert (parts_seconds, rest_seconds) == (answer.NAMES_SECONDS, draft.TABLES_SECONDS)
    assert rest[: draft.CHOICE_PASSES] == ["origin: AlfaOrigin", "style: AlfaStyle", "talent: AlfaTalent"]
    assert len(rest) == draft.CHOICE_PASSES + 1


# ---- the opening of a named entry (QA of 2026-12-15: a bard's sheet had no saves and no gear)


def test_a_named_entry_with_parts_gives_its_own_path_once() -> None:
    found = [
        passage("Expertise.", "Classes", "Bard", "Level 2: Expertise"),
        passage("Inspiration.", "Classes", "Bard", "Level 1: Bardic Inspiration"),
        passage("Small.", "Character Origins", "Species", "Gnome"),
        passage("Sage.", "Backgrounds", "Sage"),
        passage("Wizard.", "Classes", "Wizard"),
    ]
    # The species and the background have no part below their own text; the wizard is not named.
    assert entries(found, ["bard", "Gnome", "Sage", "Pip"], 3) == (("Classes", "Bard"),)
    assert entries(found, ["Bard"], 0) == ()
    # A title that only holds the name is no entry of it.
    assert entries([passage("x", "Rules", "Bardic Lore", "Notes")], ["Bard"], 3) == ()


def test_the_most_entries_are_given_in_the_order_of_the_names() -> None:
    found = [
        passage("x", "Classes", "Bard", "Level 1"),
        passage("x", "Classes", "Cleric", "Level 1"),
        passage("x", "Species", "Elf", "Elven Lineages"),
    ]
    assert entries(found, ["Elf", "Cleric", "Bard"], 2) == (("Species", "Elf"), ("Classes", "Cleric"))


def test_the_opening_is_the_entrys_own_text_and_the_sections_right_below_it() -> None:
    entry = ("Classes", "Bard")
    assert opens(passage("x", "Classes", "Bard"), entry)
    assert opens(passage("x", "Classes", "Bard", "Core Bard Traits"), entry)
    assert opens(passage("x", "classes", "BARD", "Core Bard Traits"), entry)
    assert not opens(passage("x", "Classes", "Bard", "College of Lore", "Cutting Words"), entry)
    assert not opens(passage("x", "Classes", "Paladin", "Core Paladin Traits"), entry)
    assert not opens(passage("x", "Classes"), entry)
    one = answer.lead_pass(entry)
    assert one.query == f"Bard: {answer.LEAD_QUERY}"
    assert one.whole
    assert one.deeper is not None
    assert (one.deeper.sure, one.deeper.most) == (0, answer.LEAD_PASSAGES)
    assert one.deeper.fits(passage("x", "Classes", "Bard", "Core Bard Traits"))
    assert not one.deeper.fits(passage("x", "Classes", "Paladin", "Core Paladin Traits"))


# ---- a question searched again in the section of its best passage (QA of 2026-12-15: the founding of a university)


def test_a_question_is_searched_again_in_the_sections_of_its_best_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    chapter = ("Primeira Época", "O Estudo Geral em Lisboa")
    found = [
        passage("Em 1307 foi transferida.", *chapter),
        passage("Em 1338 voltou.", *chapter),
        passage("Outra.", "Capitulo V"),
        passage("Mais uma.", "Capitulo VI"),
    ]
    asked: list[answer.Pass] = []
    monkeypatch.setattr(answer.AnswerJob, "first_sources", lambda *_args: search.Sources(found))

    def further(_self: Any, _job: Any, _checked: Any, held: Any, passes: Any, _log: Any, *, seconds: float) -> Any:
        assert seconds > 0
        asked.extend(passes)
        return held

    monkeypatch.setattr(answer.AnswerJob, "further", further)
    monkeypatch.setattr(answer.AnswerJob, "pointed_sources", lambda _self, _job, _checked, held, _log: held)
    job: Any = answer.AnswerJob.__new__(answer.AnswerJob)
    job.plan = plan.SearchPlan(("Coimbra",))
    checked: Any = type("Checked", (), {"question": "quem fundou a universidade?"})()
    none: Any = None
    job.sources(none, checked, none)
    name, first, second = asked
    assert first.query == "quem fundou a universidade? O Estudo Geral em Lisboa"
    # The second section is the next one, not a second passage of the first.
    assert second.query == "quem fundou a universidade? Capitulo V"
    assert not first.whole
    assert first.deeper is not None
    assert (first.deeper.sure, first.deeper.most) == (0, answer.SECTION_PASSAGES)
    assert first.deeper.fits(passage("Em 1290 o papa.", "primeira época", "O ESTUDO GERAL EM LISBOA"))
    assert not first.deeper.fits(passage("x", *chapter, "Notas"))
    assert not first.deeper.fits(passage("x", "Capitulo V"))
    assert name.query == "Coimbra"


def test_the_best_sections_are_the_first_different_ones_of_each_tier() -> None:
    def placed(tier: str, *path: str) -> search.Handed:
        return search.Handed(f"id-{tier}-{len(path)}", tier, 1, "x", list(path))

    found = [
        placed("campaign", "Rezdes de contradictas:"),
        placed("campaign", "REZDES DE CONTRADICTAS:"),
        placed("campaign"),
        placed("campaign", "O Estudo Geral em Lisboa"),
        placed("campaign", "Capitulo V"),
        placed("system", "Classes", "Cleric"),
    ]
    assert answer.SECTION_SEEDS == 2
    assert answer.best_sections(found) == [
        ["Rezdes de contradictas:"],
        ["O Estudo Geral em Lisboa"],
        ["Classes", "Cleric"],
    ]
    assert answer.best_sections(found, 1) == [["Rezdes de contradictas:"], ["Classes", "Cleric"]]
    assert answer.best_sections([]) == []


def test_a_question_that_found_nothing_has_no_section_to_search_again(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[answer.Pass] = []
    monkeypatch.setattr(answer.AnswerJob, "first_sources", lambda *_args: search.Sources([]))

    def further(_self: Any, _job: Any, _checked: Any, held: Any, passes: Any, _log: Any, *, seconds: float) -> Any:
        asked.extend(passes)
        return held

    monkeypatch.setattr(answer.AnswerJob, "further", further)
    monkeypatch.setattr(answer.AnswerJob, "pointed_sources", lambda _self, _job, _checked, held, _log: held)
    job: Any = answer.AnswerJob.__new__(answer.AnswerJob)
    job.plan = plan.SearchPlan()
    none: Any = None
    job.sources(none, none, none)
    assert asked == []
