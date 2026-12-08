# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from tachunk.document import HEADER, ROW, TEXT, markdown_row, page_from_finqa, render, separator_line


def test_markdown_row_escapes_pipes_and_joins_lines() -> None:
    assert markdown_row(["a", "b | c", "x\n y"]) == "| a | b \\| c | x y |"
    assert markdown_row(["", "2015"]) == "|  | 2015 |"


def test_unit_ids_follow_finqa_indexing() -> None:
    # FinQA counts the sentences before and after the table together: text_0, text_1 | text_2.
    page = page_from_finqa("P", ["first .", "second ."], [["", "2015"], ["sales", "$ 5"]], ["after ."])
    assert [u.uid for u in page.pre] == ["text_0", "text_1"]
    assert [u.uid for u in page.post] == ["text_2"]
    assert [(u.uid, u.kind) for u in page.table] == [("table_0", HEADER), ("table_1", ROW)]
    assert page.pre[0].kind == TEXT
    assert page.columns == 2
    assert separator_line(page) == "|---|---|"


def test_lone_full_stops_are_left_out_but_keep_their_number() -> None:
    page = page_from_finqa("P", ["one .", ".", "three ."], [], [" . ", "five ."])
    assert [u.uid for u in page.pre] == ["text_0", "text_2"]
    assert [u.uid for u in page.post] == ["text_4"]


def test_render_layout_and_spans() -> None:
    page = page_from_finqa("P", ["one .", "two ."], [["", "2015"], ["sales", "5"]], ["after ."])
    text, spans = render(page)
    assert text == "one .\ntwo .\n\n|  | 2015 |\n|---|---|\n| sales | 5 |\n\nafter ."
    for unit in page.units():
        start, end = spans[unit.uid]
        assert text[start:end] == unit.text


def test_page_without_table_renders_text_only() -> None:
    page = page_from_finqa("P", ["one ."], [], ["two ."])
    text, _ = render(page)
    assert text == "one .\n\ntwo ."
    assert page.header is None and page.rows == ()
