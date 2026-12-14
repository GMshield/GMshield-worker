"""Where a book points the reader to (`lanes.pointers`): the titles read in what a search found, then the passes an
answer and a draft give them."""

from __future__ import annotations

from typing import Any

import pytest

from gmshield_worker.backend.client import JobsApi
from gmshield_worker.lanes import answer, draft, plan
from gmshield_worker.lanes.pointers import own_entry, pointed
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
    assert tried == [*fixed, "Grapple", "Alert", "Unarmed Strike", "Grappled"]
