"""The short ids of one answer's sources: what the prompt shows, and the source's own id in every citation."""

from __future__ import annotations

from gmshield_worker.lanes import answer
from gmshield_worker.lanes.short_ids import short_ids
from gmshield_worker.models.output import Citation, CitationMarkers, TextDelta
from gmshield_worker.retrieval import search

A = "0195a3c0-0000-7000-8000-0000000000a1"
B = "0195a3c0-0000-7000-8000-0000000000b2"
HOUSE = "0195a3c0-0000-7000-8000-0000000000c3"
SYSTEM = "0195a3c0-0000-7000-8000-0000000000d4"
ABSENT = "0195a3c0-0000-7000-8000-0000000000e5"


def record(record_id: str, overrides: str | None = None) -> search.HandedRecord:
    return search.HandedRecord(record_id, "system", "spell", 1, "Bola de Fogo", (), [], overrides=overrides)


def test_each_source_is_shown_by_a_short_name_and_cited_by_its_own_id() -> None:
    handed = [search.Handed(A, "system", 1, "um", ["X"]), search.Handed(B, "system", 2, "dois", ["Y"])]
    short = short_ids(handed, [record(HOUSE, SYSTEM), record(SYSTEM)])

    user = answer.user_turn(short.handed, "Quanto?", (), short.records)
    assert user.index('<passage id="p1"') < user.index('<passage id="p2"') < user.index('<record id="r1"')
    assert '<record id="r1" tier="system" type="spell" overrides="r2">' in user
    for source in (A, B, HOUSE, SYSTEM):
        assert source not in user
    # What was handed over is untouched: lines and events keep the real ids.
    assert [item.passage_id for item in handed] == [A, B]

    markers = CitationMarkers()
    markers.give_named(short.passage_names)
    markers.give_named(short.record_names, records=True)
    assert markers.feed("Um[[p2]] dois[[R1]].") == [
        TextDelta("Um"),
        Citation(B, 2),
        TextDelta(" dois"),
        Citation(HOUSE, 7, record=True),
        TextDelta("."),
    ]


def test_a_name_no_source_has_cites_nothing_and_neither_does_an_id_the_model_was_not_shown() -> None:
    short = short_ids([search.Handed(A, "system", 1, "um", [])], [])
    markers = CitationMarkers()
    markers.give_named(short.passage_names)
    markers.give_named(short.record_names, records=True)

    events = markers.feed(f"a[[p2]]b[[r1]]c[[{A}]]d[[p1]]")

    assert "".join(event.text for event in events if isinstance(event, TextDelta)) == "abcd"
    assert [event for event in events if isinstance(event, Citation)] == [Citation(A, 4)]


def test_an_artifact_over_a_record_that_is_not_handed_over_names_none() -> None:
    short = short_ids([], [record(HOUSE, ABSENT)])
    assert "overrides" not in answer.user_turn([], "Quanto?", (), short.records)
