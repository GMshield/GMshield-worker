"""Short ids for the sources of one answer or draft (no contract change): what the model writes to cite one.

A source's id is a UUID of 36 characters, and the model writes it again after each statement it cites. In a character
sheet of 60 citations those ids were more than half of all it wrote: the GM waited for them, and a sheet of a higher
level reached the limit of one answer and was cut (`model.truncated`, QA of 2026-12-14). So the user turn names each
passage `p1`, `p2`, ... and each record `r1`, `r2`, ... in the order it shows them, and the model cites `[[p1]]`.

The names live inside one attempt only. `output.CitationMarkers` turns each back into its source's own id
(`give_named`), so every event, log line and stored reference holds the real id as before, and a name given to no
source cites nothing, like any unknown id.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from gmshield_worker.retrieval.search import Handed, HandedRecord

PASSAGE = "p"
RECORD = "r"


@dataclass(frozen=True)
class ShortIds:
    """The sources as the user turn shows them, and the real id of each name, passages and records apart."""

    handed: list[Handed]
    records: list[HandedRecord]
    passage_names: dict[str, str]
    record_names: dict[str, str]


def short_ids(handed: Sequence[Handed], records: Sequence[HandedRecord]) -> ShortIds:
    """`handed` and `records` under their short ids, in the same order. An artifact's `overrides` names the record it
    overrides by that record's short id; one that is not handed over keeps its id, which the user turn leaves out."""
    passages = {item.passage_id: f"{PASSAGE}{number}" for number, item in enumerate(handed, 1)}
    names = {item.record_id: f"{RECORD}{number}" for number, item in enumerate(records, 1)}
    return ShortIds(
        handed=[replace(item, passage_id=passages[item.passage_id]) for item in handed],
        records=[
            replace(
                item,
                record_id=names[item.record_id],
                overrides=names.get(item.overrides, item.overrides) if item.overrides else item.overrides,
            )
            for item in records
        ],
        passage_names={name: source for source, name in passages.items()},
        record_names={name: source for source, name in names.items()},
    )
