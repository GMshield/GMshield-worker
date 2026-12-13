"""The layout child's records (Story 1.16), from a Docling result built by hand: Docling itself runs only in the
production image (`tests/image`), where its models are. Boxes become fractions from the top-left corner whichever
origin Docling used; blocks keep reading order, with heading levels and table rows; pages are numbered as in the
version. Each page read is rendered as a WebP picture whose longer side is 2,000 pixels, never above the OCR stage's
scale (Story 1.19)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pikepdf
import pytest
from docling_core.types.doc.base import BoundingBox, CoordOrigin
from PIL import Image

from gmshield_worker.ingestion import layout, passages

WIDTH, HEIGHT = 600.0, 800.0


def bottom_left(left: float, top: float, right: float, bottom: float) -> BoundingBox:
    """A box given from the top-left corner, stored the way Docling's items store theirs (bottom-left origin)."""
    return BoundingBox(l=left, t=HEIGHT - top, r=right, b=HEIGHT - bottom, coord_origin=CoordOrigin.BOTTOMLEFT)


def provenance(page: int, box: BoundingBox, charspan: tuple[int, int] = (0, 0)) -> SimpleNamespace:
    return SimpleNamespace(page_no=page, bbox=box, charspan=charspan)


def item(label: str, text: str, *provenances: SimpleNamespace, **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(label=SimpleNamespace(value=label), text=text, prov=list(provenances), **extra)


def cell(text: str, left: float, top: float, right: float, bottom: float) -> SimpleNamespace:
    box = BoundingBox(l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT)
    return SimpleNamespace(text=text, rect=SimpleNamespace(to_bounding_box=lambda: box))


def result(items: list[SimpleNamespace], pages: list[SimpleNamespace]) -> SimpleNamespace:
    document = SimpleNamespace(iterate_items=lambda: [(entry, 1) for entry in items])
    return SimpleNamespace(document=document, pages=pages)


def page(number: int, cells: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(page_no=number, size=SimpleNamespace(width=WIDTH, height=HEIGHT), cells=cells)


def test_a_box_is_a_fraction_of_the_page_from_its_top_left_corner_clamped_and_rounded() -> None:
    assert layout.fraction_box((60, 80, 300, 400), WIDTH, HEIGHT) == [0.1, 0.1, 0.5, 0.5]
    assert layout.fraction_box((-5, 10, 700, 900), WIDTH, HEIGHT) == [0.0, 0.0125, 1.0, 1.0]
    assert layout.fraction_box((1, 1, 2, 2), 3, 3) == [0.3333, 0.3333, 0.6667, 0.6667]
    assert layout.fraction_box((1, 1, 2, 2), 0, 0) == [0.0, 0.0, 0.0, 0.0]
    assert layout.top_left_box(bottom_left(60, 80, 300, 400), WIDTH, HEIGHT) == [0.1, 0.1, 0.5, 0.5]


def test_pages_keep_reading_order_heading_levels_table_rows_and_their_numbers_in_the_version() -> None:
    table = SimpleNamespace(grid=[[SimpleNamespace(text="Item"), SimpleNamespace(text="Cost")],
                                  [SimpleNamespace(text="Rope"), SimpleNamespace(text="1 gp")]])  # fmt: skip
    items = [
        item("title", "The Book", provenance(1, bottom_left(60, 40, 300, 80))),
        item("section_header", "Combat", provenance(1, bottom_left(60, 100, 200, 120)), level=2),
        item("text", "Left column.", provenance(1, bottom_left(60, 140, 280, 400))),
        item("text", "Right column.", provenance(1, bottom_left(320, 140, 540, 400))),
        item("table", "", provenance(2, bottom_left(60, 60, 540, 200)), data=table),
        item("picture", "", provenance(2, bottom_left(60, 300, 540, 700))),
        item("page_footer", "Ignored page", provenance(9, bottom_left(0, 0, 10, 10))),
    ]
    pages = [
        page(1, [cell("The Book", 60, 40, 300, 80), cell("  ", 0, 0, 1, 1), cell("Left column.", 60, 140, 280, 160)]),
        page(2, []),
    ]

    records = layout.page_records(result(items, pages), offset=21)

    assert [record["page"] for record in records] == [21, 22]
    first, second = records
    assert first["lines"] == [
        {"text": "The Book", "box": [0.1, 0.05, 0.5, 0.1]},
        {"text": "Left column.", "box": [0.1, 0.175, 0.4667, 0.2]},
    ]
    assert [(block["label"], block["text"], block["headingLevel"]) for block in first["blocks"]] == [
        ("title", "The Book", 0),
        ("section_header", "Combat", 2),
        ("text", "Left column.", None),
        ("text", "Right column.", None),
    ]
    assert first["blocks"][3]["box"] == [0.5333, 0.175, 0.9, 0.5]
    assert all(block["rows"] is None for block in first["blocks"])
    assert [(block["label"], block["rows"]) for block in second["blocks"]] == [
        ("table", [["Item", "Cost"], ["Rope", "1 gp"]]),
        ("picture", None),
    ]
    json.dumps(records)


def test_an_item_over_two_pages_gives_each_page_its_own_part() -> None:
    spanning = item(
        "text",
        "Ends here. Goes on.",
        provenance(1, bottom_left(60, 700, 540, 780), (0, 10)),
        provenance(2, bottom_left(60, 40, 540, 60), (11, 19)),
    )
    records = layout.page_records(result([spanning], [page(1, []), page(2, [])]), offset=1)
    assert [record["blocks"][0]["text"] for record in records] == ["Ends here.", "Goes on."]


def stat_block() -> tuple[list[SimpleNamespace], list[SimpleNamespace]]:
    """A monster's page as Docling reads the SRD's: the tinted box of its statistics is a picture without text."""
    items = [
        item("section_header", "Owlbear", provenance(1, bottom_left(320, 100, 420, 120)), level=1),
        item("picture", "", provenance(1, bottom_left(318, 130, 540, 240))),
        item("text", "Skills Perception +5", provenance(1, bottom_left(320, 250, 500, 270))),
    ]
    cells = [
        cell("Owlbear", 320, 102, 420, 118),
        cell("Large Monstrosity, Unaligned", 320, 134, 450, 146),
        cell("AC 13", 320, 150, 350, 162),
        cell("Initiative +1 (11)", 420, 150, 500, 162),
        cell("HP 59 (7d10 + 21)", 320, 166, 430, 178),
        cell("Skills Perception +5", 320, 252, 500, 268),
        cell("System Reference Document", 60, 770, 220, 782),
    ]
    return items, cells


def test_a_picture_block_without_text_holds_the_lines_that_lie_in_it() -> None:
    items, cells = stat_block()
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=313)
    assert [(block["label"], block["text"]) for block in record["blocks"]] == [
        ("section_header", "Owlbear"),
        ("picture", "Large Monstrosity, Unaligned\nAC 13 Initiative +1 (11)\nHP 59 (7d10 + 21)"),
        ("text", "Skills Perception +5"),
    ]
    assert len(record["lines"]) == len(cells)


def test_the_lines_of_a_picture_reach_the_passage_of_its_section() -> None:
    items, cells = stat_block()
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=313)
    cutter = passages.PdfCutter()
    cutter.page(record)
    cut, _outline = cutter.finish()
    [whole] = cut
    assert whole["sectionPath"] == ["Owlbear"]
    assert whole["text"] == (
        "Owlbear\nLarge Monstrosity, Unaligned\nAC 13 Initiative +1 (11)\nHP 59 (7d10 + 21)\nSkills Perception +5"
    )


def test_a_line_another_block_holds_is_never_repeated_by_a_picture() -> None:
    items = [
        item("picture", "", provenance(1, bottom_left(60, 60, 540, 400))),
        item("picture", "", provenance(1, bottom_left(60, 60, 540, 400))),
        item("text", "A caption inside the picture.", provenance(1, bottom_left(60, 80, 540, 100))),
    ]
    cells = [cell("A caption inside the picture.", 60, 82, 540, 98), cell("The old bridge road", 60, 200, 200, 212)]
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=1)
    assert [block["text"] for block in record["blocks"]] == [
        "The old bridge road",
        "",
        "A caption inside the picture.",
    ]


def test_the_cells_of_a_table_are_never_repeated_by_a_picture_around_it() -> None:
    grid = [[SimpleNamespace(text="Broad sword"), SimpleNamespace(text="Fifteen gold")]]
    items = [
        item("picture", "", provenance(1, bottom_left(60, 60, 540, 400))),
        item("table", "", provenance(1, bottom_left(60, 80, 540, 200)), data=SimpleNamespace(grid=grid)),
    ]
    cells = [cell("Broad sword", 60, 90, 200, 102), cell("Fifteen gold", 300, 90, 400, 102)]
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=1)
    assert [block["text"] for block in record["blocks"]] == ["", ""]
    assert record["blocks"][1]["rows"] == [["Broad sword", "Fifteen gold"]]


@pytest.mark.parametrize(
    "marks",
    [[], ["| ~", ".", "ii —"], ["A", "B", "1", "2"], ["Old bridge"], ["wwwww. ,,, ~~~ ||| ... === *** aaa bbb"]],
)
def test_a_drawing_whose_marks_are_not_words_stays_without_text(marks: list[str]) -> None:
    items = [item("picture", "", provenance(1, bottom_left(60, 60, 540, 400)))]
    cells = [cell(mark, 60, 80 + 20 * index, 200, 92 + 20 * index) for index, mark in enumerate(marks)]
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=1)
    assert record["blocks"][0]["text"] == ""


def test_a_short_box_of_statistics_is_text_and_goes_to_the_box_it_is_printed_in() -> None:
    items = [
        item("picture", "", provenance(1, bottom_left(0, 0, 600, 800))),
        item("section_header", "Owlbear", provenance(1, bottom_left(320, 100, 420, 120)), level=1),
        item("picture", "", provenance(1, bottom_left(318, 130, 540, 240))),
    ]
    cells = [cell("CA 13", 320, 150, 350, 162), cell("PV 59 (7d10 + 21)", 320, 166, 430, 178)]
    cells.append(cell("Deslocamento 12 m", 320, 182, 430, 194))
    [record] = layout.page_records(result(items, [page(1, cells)]), offset=1)
    assert [block["text"] for block in record["blocks"]] == [
        "",
        "Owlbear",
        "CA 13\nPV 59 (7d10 + 21)\nDeslocamento 12 m",
    ]


def test_the_words_of_a_scan_join_their_rows_and_columns_never_mix() -> None:
    words = [
        {"text": "Armor", "box": [0.1, 0.10, 0.2, 0.12]},
        {"text": "Class", "box": [0.21, 0.101, 0.3, 0.121]},
        {"text": "15", "box": [0.31, 0.10, 0.33, 0.12]},
        {"text": "Speed", "box": [0.1, 0.13, 0.2, 0.15]},
        {"text": "Another column", "box": [0.6, 0.10, 0.7, 0.12]},
    ]
    assert layout.rows_of(words) == "Armor Class 15\nSpeed\nAnother column"


def test_the_child_refuses_bad_arguments_without_writing(tmp_path: Path) -> None:
    assert layout.main(["layout.py"]) == 2
    assert layout.main(["layout.py", "s.pdf", str(tmp_path / "out"), "1", "x", "2", "/models", "2"]) == 2
    source, out = tmp_path / "s.pdf", tmp_path / "out"
    assert layout.run(source, out, offset=5, first=4, last=6, artifacts=tmp_path, threads=2) == 2
    assert layout.run(source, out, offset=1, first=3, last=2, artifacts=tmp_path, threads=2) == 2
    assert layout.run(source, out, offset=1, first=1, last=1, artifacts=tmp_path, threads=0) == 2
    assert not (tmp_path / "out").exists()
    assert layout.page_file(9) == "page-0000009.json"


def test_the_child_writes_each_page_read_and_its_webp_picture_at_a_longer_side_of_2000_pixels(tmp_path: Path) -> None:
    # A batch that starts at page 5 of its version: a US Letter page, a small one, and a landscape one.
    pdf = pikepdf.Pdf.new()
    for size in ((612, 792), (100, 50), (792, 612)):
        pdf.add_blank_page(page_size=size)
    pdf.save(tmp_path / "source.pdf")
    asked: list[tuple[int, int]] = []

    def converter(_source: Path, first: int, last: int, _artifacts: Path, _threads: int) -> Any:
        asked.append((first, last))
        return result([], [page(number, [cell("Linha", 10, 10, 90, 20)]) for number in range(first, last + 1)])

    out = tmp_path / "out"
    status = layout.run(
        tmp_path / "source.pdf", out, offset=5, first=5, last=7, artifacts=tmp_path, threads=2, converter=converter
    )

    assert status == 0
    assert asked == [(1, 3)]
    manifest = json.loads((out / layout.MANIFEST).read_text(encoding="utf-8"))
    assert manifest == {
        "pages": [5, 6, 7],
        "pictures": [
            {"page": 5, "width": 1546, "height": 2000},
            {"page": 6, "width": 300, "height": 150},
            {"page": 7, "width": 2000, "height": 1546},
        ],
    }
    for item in manifest["pictures"]:
        with Image.open(out / layout.picture_file(item["page"])) as written:
            assert written.format == "WEBP"
            assert written.size == (item["width"], item["height"])
            # A blank page is white.
            assert np.array(written.convert("L")).min() > 240
    assert json.loads((out / layout.page_file(5)).read_text(encoding="utf-8"))["lines"][0]["text"] == "Linha"


def test_a_picture_is_never_enlarged_and_shrinks_to_its_longer_side(tmp_path: Path) -> None:
    assert layout.picture_scale(612, 792) == pytest.approx(2000 / 792)
    assert layout.picture_scale(100, 100) == layout.MAX_PICTURE_SCALE
    assert layout.picture_scale(14_400, 1) == pytest.approx(2000 / 14_400)
    assert layout.write_webp(np.full((300, 200, 3), 255, dtype=np.uint8), tmp_path / "small.webp") == (200, 300)
    assert layout.write_webp(np.full((3000, 1000), 0, dtype=np.uint8), tmp_path / "tall.webp") == (667, 2000)
    assert layout.write_webp(np.full((1, 9000, 3), 0, dtype=np.uint8), tmp_path / "thin.webp") == (2000, 1)
    assert layout.picture_file(12) == "page-0000012.webp"
