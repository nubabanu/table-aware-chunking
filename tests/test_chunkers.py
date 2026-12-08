# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from collections import Counter

import pytest

from tachunk import settings
from tachunk.chunkers import (
    Chunk,
    chunk_page,
    context_line,
    fixed_size,
    merge,
    recursive,
    split_at,
    structure_aware,
    table_chunks,
    token_windows,
)
from tachunk.document import HEADER_ID, Page, page_from_finqa, separator_line
from tachunk.tokens import WordTokenizer

from .helpers import sample_page, words

TOK = WordTokenizer()
BUDGETS = (12, 20, 32, 64, 256)


def all_chunkers(page: Page, budget: int) -> dict[str, list[Chunk]]:
    return {name: chunk_page(name, page, TOK, budget, Counter()) for name in settings.CHUNKERS}


@pytest.mark.parametrize("budget", BUDGETS)
def test_every_chunk_respects_the_budget(budget: int) -> None:
    page = sample_page()
    for name, chunks in all_chunkers(page, budget).items():
        assert chunks, name
        assert all(TOK.count(c.text) == c.tokens <= budget for c in chunks), name


@pytest.mark.parametrize("budget", BUDGETS)
def test_every_unit_lands_in_some_chunk(budget: int) -> None:
    page = sample_page()
    for name, chunks in all_chunkers(page, budget).items():
        part: set[str] = set().union(*(c.part for c in chunks))
        assert part == {u.uid for u in page.units()}, name


@pytest.mark.parametrize("budget", BUDGETS)
def test_full_units_are_really_in_the_chunk_text(budget: int) -> None:
    page = sample_page()
    texts = {u.uid: u.text for u in page.units()}
    for name, chunks in all_chunkers(page, budget).items():
        for c in chunks:
            assert c.full <= c.part, name
            assert all(texts[uid] in c.text for uid in c.full), name
            assert all(c.page_id == page.page_id for c in chunks)


@pytest.mark.parametrize("budget", (20, 32, 64))
def test_recursive_and_structure_keep_every_unit_that_fits_whole(budget: int) -> None:
    page = sample_page()
    fitting = {u.uid for u in page.units() if TOK.count(u.text) <= budget}
    for name in ("recursive", "structure", "structure+context"):
        full: set[str] = set().union(*(c.full for c in chunk_page(name, page, TOK, budget)))
        assert fitting <= full, name


def test_fixed_windows_have_the_budget_and_the_overlap() -> None:
    text = words("w", 50)
    windows = token_windows(text, 0, len(text), TOK, budget=20, overlap=5)
    pieces = [text[s:e].split() for s, e in windows]
    assert [len(p) for p in pieces] == [20, 20, 20]  # starts at word 0, 15, 30
    assert pieces[0][-5:] == pieces[1][:5]
    assert pieces[1][-5:] == pieces[2][:5]
    assert pieces[2][-1] == "w49"
    with pytest.raises(ValueError):
        token_windows(text, 0, len(text), TOK, budget=10, overlap=10)


def test_fixed_size_cuts_through_table_rows() -> None:
    page = sample_page(pre=(10,), rows=10, post=(3,))
    chunks = fixed_size(page, TOK, 16, 2)
    cut_rows = {uid for c in chunks for uid in c.part - c.full if uid.startswith("table_")}
    assert cut_rows  # blind to structure: some row is split between two windows


def test_split_at_keeps_separators_and_tiles_the_text() -> None:
    text = "a b\n\nc\n\nd"
    pieces = split_at(text, 0, len(text), "\n\n")
    assert [text[s:e] for s, e in pieces] == ["a b\n\n", "c\n\n", "d"]
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text)


def test_merge_carries_the_overlap_like_langchain() -> None:
    lines = ["one two three", "four five", "six seven eight", "nine"]
    text = "\n".join(lines)
    pieces = split_at(text, 0, len(text), "\n")
    merged = [text[s:e].strip() for s, e in merge(text, pieces, TOK, budget=6, overlap=2)]
    # "four five" (2 tokens) fits in the overlap and is carried into the next chunk, which then fills up.
    assert merged == ["one two three\nfour five", "four five\nsix seven eight\nnine"]


def test_recursive_falls_back_to_words_for_a_long_sentence() -> None:
    page = page_from_finqa("P", [words("x", 30) + " ."], [], [])
    chunks = recursive(page, TOK, 10, 0)
    assert all(c.tokens <= 10 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == (words("x", 30) + " .").split()


def test_recursive_does_not_repeat_the_header_when_it_splits_a_table() -> None:
    page = sample_page(pre=(3,), rows=12, post=(3,))
    chunks = recursive(page, TOK, 24, 3)
    table_parts = [c for c in chunks if any(u.startswith("table_") for u in c.part)]
    assert len(table_parts) > 1
    assert sum(HEADER_ID in c.full for c in table_parts) == 1


def test_structure_keeps_a_fitting_table_whole_in_its_own_chunk() -> None:
    page = sample_page(rows=4)
    chunks = structure_aware(page, TOK, 64, 8)
    table_ids = {u.uid for u in page.table}
    with_table = [c for c in chunks if c.part & table_ids]
    assert len(with_table) == 1
    assert with_table[0].full == table_ids  # the whole table, and no text sentence with it


@pytest.mark.parametrize("budget", (32, 40, 48, 64))
def test_structure_never_splits_a_row_and_repeats_the_header(budget: int) -> None:
    # With WordTokenizer the header and separator line of the sample table cost 20 tokens, a row 7.
    page = sample_page(rows=15)
    assert page.header is not None
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, budget, context=False, stats=stats)
    assert stats["tables_split"] == 1
    head = page.header.text + "\n" + separator_line(page) + "\n"
    rows_seen = []
    for piece in pieces:
        assert piece.text.startswith(head)
        assert piece.part == piece.full  # no row is only partly in a piece
        rows_seen += sorted((u for u in piece.full if u != HEADER_ID), key=lambda u: int(u.split("_")[1]))
    assert rows_seen == [u.uid for u in page.rows]  # every row exactly once, in order


def test_structure_context_sentence_goes_in_front_of_every_table_piece() -> None:
    page = sample_page(pre=(5, 6), rows=15)
    assert page.header is not None
    pieces = table_chunks(page, TOK, 48, context=True)
    sentence = page.pre[-1]
    assert len(pieces) > 1
    assert all(p.text.startswith(sentence.text + "\n" + page.header.text) for p in pieces)
    assert all(sentence.uid in p.full for p in pieces)


def test_a_long_context_sentence_is_cut_and_counts_only_in_part() -> None:
    page = sample_page(pre=(30,), rows=3)
    ctx_8 = context_line(page, TOK, 8)
    assert ctx_8 is not None
    unit, text, whole = ctx_8
    assert not whole and TOK.count(text) <= 8 and unit.text.startswith(text)
    pieces = table_chunks(page, TOK, 64, context=True)  # the context may take 64 // 4 = 16 tokens
    ctx_16 = context_line(page, TOK, 16)
    assert ctx_16 is not None
    assert all(unit.uid in p.part and unit.uid not in p.full for p in pieces)
    assert all(p.text.startswith(ctx_16[1] + "\n|") for p in pieces)


def test_separator_line_is_left_off_so_the_header_stays_with_its_rows() -> None:
    # Header 5, separator 9, row 5. At budget 17, header + separator + row is 19 and header + row is 10.
    page = page_from_finqa("P", ["intro ."], [["h1", "h2"], ["a", "1"], ["b", "2"], ["c", "3"]], [])
    assert page.header is not None
    sep = separator_line(page)
    assert TOK.count(page.header.text) + TOK.count(sep) + TOK.count(page.rows[0].text) > 17
    assert TOK.count(page.header.text) + TOK.count(page.rows[0].text) <= 17
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 17, stats=stats)
    assert stats["rows_without_header"] == 0 and stats["header_alone"] == 0 and stats["rows_cut"] == 0
    assert stats["separator_dropped"] == 2
    assert [sorted(p.full) for p in pieces] == [["table_0", "table_1", "table_2"], ["table_0", "table_3"]]
    assert all(p.text.startswith(page.header.text + "\n") and sep not in p.text for p in pieces)
    assert all(p.part == p.full and p.tokens <= 17 for p in pieces)
    # The caption fits in the room the separator was using, so it stays on every piece too.
    with_caption = table_chunks(page, TOK, 17, context=True)
    assert all(p.text.startswith("intro .\n" + page.header.text + "\n") and sep not in p.text for p in with_caption)
    assert all("text_0" in p.full and HEADER_ID in p.full and p.tokens <= 17 for p in with_caption)
    # One token tighter, the caption no longer fits, and the header still does.
    tight = table_chunks(page, TOK, 11, context=True)
    assert tight
    assert all(HEADER_ID in p.full and "text_0" not in p.full and sep not in p.text and p.tokens <= 11 for p in tight)


def test_table_packed_into_one_piece_without_separator_is_not_counted_as_split() -> None:
    # Header 5, separator 9, two 5-token rows. With separator each row needs its own group,
    # but without the separator the header and both rows fit in 15 tokens (one piece at budget 17).
    page = page_from_finqa("P", ["intro ."], [["h1", "h2"], ["a", "1"], ["b", "2"]], [])
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 17, stats=stats)
    assert len(pieces) == 1
    assert sorted(pieces[0].full) == ["table_0", "table_1", "table_2"]
    assert stats["tables"] == 1 and stats["tables_split"] == 0 and stats["separator_dropped"] == 1


def test_dropping_context_sentence_repacks_rows_into_one_chunk() -> None:
    # Sentence 6 (cap 24 // 4 = 6), header 5, separator 9, each data row 5.
    # Header + separator + one row + sentence is 25 (> 24), so the sentence is dropped;
    # once dropped, header + separator + both rows is 24 and fits in one chunk.
    page = page_from_finqa("P", ["one two three four five ."], [["h1", "h2"], ["a", "1"], ["b", "2"]], [])
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 24, context=True, stats=stats)
    assert len(pieces) == 1
    assert pieces[0].text == "| h1 | h2 |\n|---|---|\n| a | 1 |\n| b | 2 |"
    assert pieces[0].tokens == 24
    assert sorted(pieces[0].full) == ["table_0", "table_1", "table_2"]
    assert pieces[0].part == pieces[0].full
    assert stats["tables"] == 1 and stats["tables_split"] == 0 and stats["context_dropped"] == 1
    assert [p.text for p in pieces] == [p.text for p in table_chunks(page, TOK, 24, context=False)]


def test_dropping_context_repacks_dropped_runs_while_keeping_fitting_context() -> None:
    # Sentence 6, header 5, separator 9, budget 24.
    # Rows a, b, d cost 5 tokens (25 with sentence -> dropped); row c costs 4 tokens (24 with sentence -> kept).
    # Consecutive dropped rows a and b pack together (24 tokens), row c keeps the context sentence (24 tokens),
    # and trailing dropped row d gets its own piece without context (19 tokens).
    page = page_from_finqa(
        "P",
        ["one two three four five ."],
        [["h1", "h2"], ["a", "1"], ["b", "2"], ["c", ""], ["d", "4"]],
        [],
    )
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 24, context=True, stats=stats)
    assert [sorted(p.full) for p in pieces] == [
        ["table_0", "table_1", "table_2"],
        ["table_0", "table_3", "text_0"],
        ["table_0", "table_4"],
    ]
    assert [p.tokens for p in pieces] == [24, 24, 19]
    assert pieces[1].text.startswith("one two three four five .\n| h1 | h2 |\n|---|---|\n| c |  |")
    assert stats["tables"] == 1 and stats["tables_split"] == 1 and stats["context_dropped"] == 2


def test_dropping_context_repacks_many_rows_and_handles_header_only_table() -> None:
    # Three 5-token rows at budget 24 pack into 2 pieces (not 3) after the 6-token sentence is dropped.
    page = page_from_finqa("P", ["one two three four five ."], [["h1", "h2"], ["a", "1"], ["b", "2"], ["c", "3"]], [])
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 24, context=True, stats=stats)
    assert [sorted(p.full) for p in pieces] == [["table_0", "table_1", "table_2"], ["table_0", "table_3"]]
    assert stats["tables"] == 1 and stats["tables_split"] == 1 and stats["context_dropped"] == 2

    # Header-only table (header 5 + separator 9 = 14) with 4-token sentence (cap 16 // 4 = 4):
    # 18 > 16 with context, 14 <= 16 without context.
    header_only = page_from_finqa("H", ["one two three ."], [["h1", "h2"]], [])
    header_stats: Counter[str] = Counter()
    header_pieces = table_chunks(header_only, TOK, 16, context=True, stats=header_stats)
    assert len(header_pieces) == 1
    assert header_pieces[0].text == "| h1 | h2 |\n|---|---|"
    assert header_stats["context_dropped"] == 1
    assert header_stats["tables_split"] == 0 and header_stats["header_alone"] == 0


def test_table_with_early_flushed_headerless_row_is_still_counted() -> None:
    # Header 5, first row 12 (does not fit with header at budget 16), second row 5 (fits without separator).
    page = page_from_finqa("P", ["intro ."], [["h1", "h2"], ["r", words("v", 8)], ["a", "1"]], [])
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 16, stats=stats)
    assert stats["rows_without_header"] == 1
    assert stats["tables_with_rows_without_header"] == 1
    assert stats["separator_dropped"] == 1 and stats["header_alone"] == 0
    assert [sorted(p.full) for p in pieces] == [["table_1"], ["table_0", "table_2"]]


def test_rows_too_long_for_their_header_are_grouped_without_it_and_the_header_kept_apart() -> None:
    # Header is 5 tokens and a row is 12, so at budget 16 they do not fit even with the separator left off.
    page = page_from_finqa("P", ["intro ."], [["h1", "h2"], ["r", words("v", 8)], ["s", words("w", 8)]], [])
    assert page.header is not None
    assert TOK.count(page.header.text) + TOK.count(page.rows[0].text) > 16
    assert TOK.count(page.rows[0].text) <= 16
    assert TOK.count(page.header.text) + TOK.count(separator_line(page)) <= 16
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 16, stats=stats)
    assert stats["rows_without_header"] == 2 and stats["tables_with_rows_without_header"] == 1
    assert stats["header_alone"] == 1 and stats["rows_cut"] == 0 and stats["separator_dropped"] == 0
    assert [sorted(p.full) for p in pieces] == [["table_0"], ["table_1"], ["table_2"]]
    assert all(p.part == p.full and p.tokens <= 16 for p in pieces)
    assert HEADER_ID not in pieces[1].full and HEADER_ID not in pieces[2].full


def test_a_row_longer_than_the_budget_is_cut_and_counted() -> None:
    page = page_from_finqa("P", ["intro ."], [["h1", "h2"], ["r", words("v", 12)], ["s", "1"]], [])
    stats: Counter[str] = Counter()
    pieces = table_chunks(page, TOK, 8, stats=stats)
    assert stats["rows_cut"] == 1 and stats["header_cut"] == 1
    assert all(p.tokens <= 8 for p in pieces)
    assert set().union(*(p.part for p in pieces)) == {"table_0", "table_1", "table_2"}
    assert "table_1" not in set().union(*(p.full for p in pieces))


def test_text_sections_are_split_like_the_recursive_splitter() -> None:
    page = page_from_finqa("P", [words("a", 5) + " .", words("b", 5) + " .", words("c", 5) + " ."], [], [])
    assert [c.text for c in structure_aware(page, TOK, 14, 0)] == [c.text for c in recursive(page, TOK, 14, 0)]


def test_unknown_chunker_is_refused() -> None:
    with pytest.raises(ValueError):
        chunk_page("semantic", sample_page(), TOK, 64)


def test_with_the_real_tokenizer_if_it_is_cached() -> None:
    from tachunk.fetch import load_tokenizer
    from tachunk.tokens import HuggingFaceTokenizer

    try:
        tok = HuggingFaceTokenizer(load_tokenizer(settings.DEFAULT_EMBEDDER))
    except (OSError, ValueError):  # not in the local cache and no network: nothing to check here
        pytest.skip("the embedding model's tokenizer is not available")
    page = sample_page(pre=(40, 25), rows=20, post=(30,), columns=5)
    for budget in settings.BUDGETS:
        for name in settings.CHUNKERS:
            chunks = chunk_page(name, page, tok, budget)
            assert all(tok.count(c.text) == c.tokens <= budget for c in chunks), (name, budget)
            assert set().union(*(c.part for c in chunks)) == {u.uid for u in page.units()}
