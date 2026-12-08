# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A FinQA page as evidence units, and the one way every chunker renders it.

A page has text before the table, one table and text after it. FinQA names
its evidence units itself: "text_j" is sentence j of the text before and
after the table (counted together), "table_i" is row i of the table, where
row 0 is the header. Those names are kept as unit ids, so that the gold
evidence of a question can be looked up in any chunk.

Every chunker sees the same rendering: one sentence per line, the table as
Markdown (header, separator line, one line per row), and a blank line
between the text before the table, the table, and the text after it.
"""

from dataclasses import dataclass

TEXT, HEADER, ROW = "text", "header", "row"
HEADER_ID = "table_0"


@dataclass(frozen=True)
class Unit:
    uid: str  # FinQA's own name: "text_3" or "table_2"
    kind: str  # TEXT, HEADER or ROW
    text: str  # the rendered text: a sentence, or one Markdown table line


@dataclass(frozen=True)
class Page:
    page_id: str
    pre: tuple[Unit, ...]
    table: tuple[Unit, ...]  # the header first, if the page has a table
    post: tuple[Unit, ...]
    columns: int = 0  # number of table columns, for the Markdown separator line

    def units(self) -> tuple[Unit, ...]:
        return self.pre + self.table + self.post

    @property
    def header(self) -> Unit | None:
        return self.table[0] if self.table else None

    @property
    def rows(self) -> tuple[Unit, ...]:
        return self.table[1:]


def cell(text: str) -> str:
    """One table cell for Markdown: no line breaks, and a literal | escaped."""
    return " ".join(text.split()).replace("|", "\\|")


def markdown_row(cells: list[str]) -> str:
    return "| " + " | ".join(cell(c) for c in cells) + " |"


def markdown_separator(columns: int) -> str:
    return "|" + "---|" * max(columns, 1)


def is_content(sentence: str) -> bool:
    """FinQA keeps a lone "." as a sentence about 5,500 times. It carries nothing and is left out."""
    return sentence.strip() not in ("", ".")


def page_from_finqa(page_id: str, pre_text: list[str], table: list[list[str]], post_text: list[str]) -> Page:
    sentences = pre_text + post_text
    units = [Unit(f"text_{j}", TEXT, " ".join(s.split())) for j, s in enumerate(sentences)]
    pre = tuple(u for u in units[: len(pre_text)] if is_content(u.text))
    post = tuple(u for u in units[len(pre_text) :] if is_content(u.text))
    rows = tuple(Unit(f"table_{i}", HEADER if i == 0 else ROW, markdown_row(cells)) for i, cells in enumerate(table))
    columns = max((len(cells) for cells in table), default=0)
    return Page(page_id, pre, rows, post, columns)


def separator_line(page: Page) -> str:
    return markdown_separator(page.columns)


def table_lines(page: Page, rows: tuple[Unit, ...] | None = None) -> list[tuple[Unit | None, str]]:
    """The header, the separator line (no unit) and the given rows (all rows by default)."""
    if not page.table:
        return []
    assert page.header is not None
    chosen = page.rows if rows is None else rows
    return [(page.header, page.header.text), (None, separator_line(page)), *((u, u.text) for u in chosen)]


def compose(blocks: list[list[tuple[Unit | None, str]]]) -> tuple[str, dict[str, tuple[int, int]]]:
    """Join lines into one text: lines with "\\n", blocks with a blank line. Return the text and each unit's span."""
    parts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    position = 0
    for block in (b for b in blocks if b):
        if parts:
            parts.append("\n\n")
            position += 2
        for number, (unit, line) in enumerate(block):
            if number:
                parts.append("\n")
                position += 1
            if unit is not None:
                spans[unit.uid] = (position, position + len(line))
            parts.append(line)
            position += len(line)
    return "".join(parts), spans


def render(page: Page) -> tuple[str, dict[str, tuple[int, int]]]:
    """The whole page as one text, and the character span of every unit in it."""
    return compose([[(u, u.text) for u in page.pre], table_lines(page), [(u, u.text) for u in page.post]])
