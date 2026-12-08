# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Three ways to cut a page into chunks of at most `budget` tokens.

- fixed_size: windows of `budget` tokens over the rendered page, each window
  starting `overlap` tokens before the previous one ended. Blind to structure.
- recursive: split at blank lines, then at line breaks, then after ". ",
  then at spaces, and merge neighbouring pieces back up to the budget with
  some overlap. This follows the algorithm of LangChain's
  RecursiveCharacterTextSplitter, with tokens as the length.
- structure_aware: the text before and after the table is split exactly as
  `recursive` splits it, but the table becomes chunks of its own: the whole
  table if it fits, otherwise groups of whole rows, each with the header row
  and the Markdown separator line repeated. The separator line is left off a
  piece when keeping it would put the header in a different chunk from a row
  that fits without it. With `context=True` the sentence right before the
  table is put in front of every table chunk as well.

Every chunk records which evidence units it holds entirely (`full`) and
which it holds at least in part (`part`), from exact character spans.
"""

from collections import Counter
from dataclasses import dataclass

from tachunk import settings
from tachunk.document import Page, Unit, compose, render, separator_line
from tachunk.tokens import Tokenizer


@dataclass(frozen=True)
class Chunk:
    page_id: str
    text: str
    tokens: int
    full: frozenset[str]  # units whose whole text is in the chunk
    part: frozenset[str]  # units with at least one character in the chunk (includes `full`)


def strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def span_chunk(
    page_id: str, doc: str, spans: dict[str, tuple[int, int]], start: int, end: int, tok: Tokenizer
) -> Chunk | None:
    """The chunk doc[start:end], without surrounding whitespace, or None if nothing is left."""
    start, end = strip_span(doc, start, end)
    if start >= end:
        return None
    text = doc[start:end]
    full = frozenset(u for u, (s, e) in spans.items() if start <= s and e <= end)
    part = frozenset(u for u, (s, e) in spans.items() if s < end and start < e)
    return Chunk(page_id, text, tok.count(text), full, part)


def length(doc: str, start: int, end: int, tok: Tokenizer) -> int:
    start, end = strip_span(doc, start, end)
    return tok.count(doc[start:end]) if start < end else 0


def token_windows(doc: str, start: int, end: int, tok: Tokenizer, budget: int, overlap: int) -> list[tuple[int, int]]:
    """Spans of at most `budget` tokens over doc[start:end]; each starts `overlap` tokens before the last ended."""
    if not 0 <= overlap < budget:
        raise ValueError("the overlap must be at least 0 and smaller than the budget")
    offsets = [(start + a, start + b) for a, b in tok.offsets(doc[start:end]) if b > a]
    windows = []
    first = 0
    while first < len(offsets):
        last = min(first + budget, len(offsets))
        # Cutting a text between two tokens can make it tokenize into one more token; shrink until it fits.
        while last - first > 1 and length(doc, offsets[first][0], offsets[last - 1][1], tok) > budget:
            last -= 1
        windows.append((offsets[first][0], offsets[last - 1][1]))
        if last == len(offsets):
            break
        first = max(last - overlap, first + 1)
    return windows


def fixed_size(page: Page, tok: Tokenizer, budget: int, overlap: int) -> list[Chunk]:
    doc, spans = render(page)
    chunks = (
        span_chunk(page.page_id, doc, spans, s, e, tok)
        for s, e in token_windows(doc, 0, len(doc), tok, budget, overlap)
    )
    return [c for c in chunks if c is not None]


def split_at(doc: str, start: int, end: int, separator: str) -> list[tuple[int, int]]:
    """Pieces that tile doc[start:end] exactly; each separator stays at the end of the piece before it."""
    pieces = []
    position = start
    while position < end:
        found = doc.find(separator, position, end)
        if found == -1:
            pieces.append((position, end))
            break
        pieces.append((position, found + len(separator)))
        position = found + len(separator)
    return pieces


def merge(doc: str, pieces: list[tuple[int, int]], tok: Tokenizer, budget: int, overlap: int) -> list[tuple[int, int]]:
    """Merge neighbouring pieces up to the budget. After each chunk, the last pieces that fit in `overlap` tokens
    are carried over into the next one, as in LangChain's _merge_splits."""
    chunks = []
    current: list[tuple[int, int]] = []
    for piece in pieces:
        if current and length(doc, current[0][0], piece[1], tok) > budget:
            chunks.append((current[0][0], current[-1][1]))
            while current and (
                length(doc, current[0][0], current[-1][1], tok) > overlap
                or length(doc, current[0][0], piece[1], tok) > budget
            ):
                current.pop(0)
        current.append(piece)
    if current:
        chunks.append((current[0][0], current[-1][1]))
    return chunks


def split_recursive(
    doc: str,
    start: int,
    end: int,
    tok: Tokenizer,
    budget: int,
    overlap: int,
    separators: tuple[str, ...] = settings.SEPARATORS,
) -> list[tuple[int, int]]:
    """Spans of at most `budget` tokens that cover doc[start:end]."""
    start, end = strip_span(doc, start, end)
    if start >= end:
        return []
    if length(doc, start, end, tok) <= budget:
        return [(start, end)]
    for number, separator in enumerate(separators):
        if doc.find(separator, start, end) != -1:
            rest = separators[number + 1 :]
            break
    else:  # no separator left inside: cut by tokens
        return token_windows(doc, start, end, tok, budget, 0)
    result: list[tuple[int, int]] = []
    fitting: list[tuple[int, int]] = []
    for piece in split_at(doc, start, end, separator):
        if length(doc, *piece, tok) <= budget:
            fitting.append(piece)
            continue
        if fitting:
            result += merge(doc, fitting, tok, budget, overlap)
            fitting = []
        result += split_recursive(doc, *piece, tok, budget, overlap, rest)
    if fitting:
        result += merge(doc, fitting, tok, budget, overlap)
    return result


def recursive(page: Page, tok: Tokenizer, budget: int, overlap: int) -> list[Chunk]:
    doc, spans = render(page)
    chunks = (
        span_chunk(page.page_id, doc, spans, s, e, tok)
        for s, e in split_recursive(doc, 0, len(doc), tok, budget, overlap)
    )
    return [c for c in chunks if c is not None]


def text_chunks(page_id: str, units: tuple[Unit, ...], tok: Tokenizer, budget: int, overlap: int) -> list[Chunk]:
    doc, spans = compose([[(u, u.text) for u in units]])
    chunks = (
        span_chunk(page_id, doc, spans, s, e, tok) for s, e in split_recursive(doc, 0, len(doc), tok, budget, overlap)
    )
    return [c for c in chunks if c is not None]


def context_line(page: Page, tok: Tokenizer, limit: int) -> tuple[Unit, str, bool] | None:
    """The sentence right before the table, cut to at most `limit` tokens: (unit, text, whole?)."""
    if not page.pre or not page.table or limit <= 0:
        return None
    unit = page.pre[-1]
    if tok.count(unit.text) <= limit:
        return unit, unit.text, True
    offsets = [o for o in tok.offsets(unit.text) if o[1] > o[0]]
    last = limit
    while last > 1 and tok.count(unit.text[: offsets[last - 1][1]].rstrip()) > limit:
        last -= 1
    return unit, unit.text[: offsets[last - 1][1]].rstrip(), False


def table_piece(
    page: Page,
    rows: list[Unit],
    tok: Tokenizer,
    context: tuple[Unit, str, bool] | None,
    header: bool = True,
    separator: bool = True,
) -> Chunk:
    lines: list[tuple[Unit | None, str]] = []
    if context is not None:
        unit, text, whole = context
        lines.append((unit if whole else None, text))
    if header:
        assert page.header is not None
        lines.append((page.header, page.header.text))
        # The separator is Markdown syntax, not evidence. Callers leave it off when it is what
        # would push the header into a chunk of its own.
        if separator:
            lines.append((None, separator_line(page)))
    lines += [(u, u.text) for u in rows]
    text, spans = compose([lines])
    full = frozenset(spans)
    part = full | ({context[0].uid} if context is not None and not context[2] else frozenset())
    return Chunk(page.page_id, text, tok.count(text), full, frozenset(part))


def cut_unit(page_id: str, unit: Unit, tok: Tokenizer, budget: int) -> list[Chunk]:
    """A unit that is longer than the budget on its own, cut into token windows."""
    doc, spans = compose([[(unit, unit.text)]])
    chunks = (span_chunk(page_id, doc, spans, s, e, tok) for s, e in token_windows(doc, 0, len(doc), tok, budget, 0))
    return [c for c in chunks if c is not None]


Context = tuple[Unit, str, bool]


def _row_groups(
    page: Page,
    rows: tuple[Unit, ...] | list[Unit],
    tok: Tokenizer,
    budget: int,
    context: Context | None,
    *,
    header: bool = True,
    separator: bool = True,
) -> list[list[Unit]]:
    """One greedy pass over `rows`. A row starts a new group only when the current one would exceed `budget`."""
    groups: list[list[Unit]] = []
    current: list[Unit] = []
    for row in rows:
        if (
            current
            and table_piece(page, [*current, row], tok, context, header=header, separator=separator).tokens > budget
        ):
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)
    return groups


def group_rows(page: Page, tok: Tokenizer, budget: int, ctx: Context | None) -> list[list[Unit]]:
    """Greedy groups of whole rows that fit with the header and the separator line."""
    # A table with no body rows is still one (empty) group, so the header can be emitted.
    return _row_groups(page, page.rows, tok, budget, ctx) or [[]]


def _pack_rows(
    page: Page,
    rows: list[Unit],
    tok: Tokenizer,
    budget: int,
    chunks: list[Chunk],
    context: Context | None,
    *,
    header: bool = True,
    separator: bool = True,
) -> int:
    """Append budget-sized groups of `rows`. Return how many chunks were appended."""
    groups = _row_groups(page, rows, tok, budget, context, header=header, separator=separator)
    for group in groups:
        chunks.append(table_piece(page, group, tok, context, header=header, separator=separator))
    return len(groups)


def append_rows_without_header(
    page: Page, loose: list[Unit], tok: Tokenizer, budget: int, chunks: list[Chunk], stats: Counter[str]
) -> None:
    pending: list[Unit] = []
    for row in loose:
        if tok.count(row.text) > budget:
            _pack_rows(page, pending, tok, budget, chunks, None, header=False)
            pending = []
            stats["rows_cut"] += 1
            chunks.extend(cut_unit(page.page_id, row, tok, budget))
            continue
        pending.append(row)
    _pack_rows(page, pending, tok, budget, chunks, None, header=False)
    stats["rows_without_header"] += len(loose)
    loose.clear()


def append_rows_without_context(
    page: Page,
    without_context: list[Unit],
    tok: Tokenizer,
    budget: int,
    chunks: list[Chunk],
    stats: Counter[str],
) -> None:
    """Pack rows that fit with the header and separator once the context sentence is dropped."""
    if not without_context:
        return
    pieces = _pack_rows(page, without_context, tok, budget, chunks, None)
    stats["context_dropped"] += pieces
    without_context.clear()


def append_rows_without_separator(
    page: Page,
    held: list[Unit],
    held_context: Context | None,
    ctx: Context | None,
    tok: Tokenizer,
    budget: int,
    chunks: list[Chunk],
    stats: Counter[str],
) -> None:
    """Pack rows that fit with the header only after the separator line is left off."""
    if not held:
        return
    pieces = _pack_rows(page, held, tok, budget, chunks, held_context, separator=False)
    stats["separator_dropped"] += pieces
    if held_context is None and ctx is not None:
        stats["context_dropped"] += pieces
    held.clear()


def header_without_separator(
    page: Page, row: Unit, tok: Tokenizer, budget: int, ctx: Context | None
) -> tuple[bool, Context | None]:
    """The row fits with its header once the separator is left off, and which context sentence still fits."""
    if ctx is not None and table_piece(page, [row], tok, ctx, separator=False).tokens <= budget:
        return True, ctx
    if table_piece(page, [row], tok, None, separator=False).tokens <= budget:
        return True, None
    return False, None


def chunks_for_groups(
    page: Page,
    groups: list[list[Unit]],
    tok: Tokenizer,
    budget: int,
    ctx: Context | None,
    stats: Counter[str],
) -> list[Chunk]:
    chunks: list[Chunk] = []
    loose: list[Unit] = []  # rows that do not fit with the header, grouped without it
    held: list[Unit] = []  # rows that fit with the header once the separator line is left off
    without_context: list[Unit] = []  # rows that fit with the header and separator once context is dropped
    held_context: Context | None = None
    rows_without_header_before = stats["rows_without_header"]
    for rows in groups:
        piece = table_piece(page, rows, tok, ctx)
        if piece.tokens <= budget:
            append_rows_without_header(page, loose, tok, budget, chunks, stats)
            append_rows_without_separator(page, held, held_context, ctx, tok, budget, chunks, stats)
            append_rows_without_context(page, without_context, tok, budget, chunks, stats)
            held_context = None
            chunks.append(piece)
            continue
        if ctx is not None:
            no_context = table_piece(page, rows, tok, None)
            if no_context.tokens <= budget:
                append_rows_without_header(page, loose, tok, budget, chunks, stats)
                append_rows_without_separator(page, held, held_context, ctx, tok, budget, chunks, stats)
                held_context = None
                if rows:
                    without_context.extend(rows)
                else:
                    chunks.append(no_context)
                    stats["context_dropped"] += 1
                continue
        # Only a group of one row can get here. Leave the separator off before giving up on the header.
        fits, row_context = (
            header_without_separator(page, rows[0], tok, budget, ctx) if len(rows) == 1 else (False, None)
        )
        if fits:
            append_rows_without_header(page, loose, tok, budget, chunks, stats)
            append_rows_without_context(page, without_context, tok, budget, chunks, stats)
            if held and held_context != row_context:
                append_rows_without_separator(page, held, held_context, ctx, tok, budget, chunks, stats)
                held_context = None
            held_context = row_context
            held.append(rows[0])
            continue
        append_rows_without_context(page, without_context, tok, budget, chunks, stats)
        append_rows_without_separator(page, held, held_context, ctx, tok, budget, chunks, stats)
        held_context = None
        loose.extend(rows)
    append_rows_without_context(page, without_context, tok, budget, chunks, stats)
    append_rows_without_separator(page, held, held_context, ctx, tok, budget, chunks, stats)
    if loose:
        append_rows_without_header(page, loose, tok, budget, chunks, stats)
    if stats["rows_without_header"] > rows_without_header_before:
        stats["tables_with_rows_without_header"] += 1
    return chunks


def add_header_if_missing(page: Page, chunks: list[Chunk], tok: Tokenizer, budget: int, stats: Counter[str]) -> None:
    assert page.header is not None
    if any(page.header.uid in chunk.full for chunk in chunks):
        return
    header = table_piece(page, [], tok, None)  # the header and the separator line
    stats["header_alone"] += 1
    if header.tokens <= budget:
        chunks.insert(0, header)
        return
    stats["header_cut"] += 1
    chunks[:0] = cut_unit(page.page_id, page.header, tok, budget)


def table_chunks(
    page: Page, tok: Tokenizer, budget: int, context: bool = False, stats: Counter[str] | None = None
) -> list[Chunk]:
    """The table as one chunk if it fits; else groups of whole rows, filled in order, each with the header.

    Rare cases, all counted in `stats` so that they show in the results:
    - the context sentence does not fit with the header and one row: that piece goes without it,
      and consecutive such rows are packed together into the freed budget;
    - the Markdown separator line is what keeps the header from fitting with a row: that piece leaves
      the separator off (`separator_dropped`) so the header, and the context sentence if it still fits,
      stay with the row;
    - a row does not fit even with the header and no separator: such rows are grouped without the header,
      and the header gets a chunk of its own if no other chunk holds it;
    - a row is longer than the budget on its own: it is cut into token windows.
    """
    if not page.table:
        return []
    assert page.header is not None
    stats = Counter() if stats is None else stats
    ctx = context_line(page, tok, budget // settings.CONTEXT_SHARE) if context else None
    groups = group_rows(page, tok, budget, ctx)
    stats["tables"] += 1
    chunks = chunks_for_groups(page, groups, tok, budget, ctx, stats)
    add_header_if_missing(page, chunks, tok, budget, stats)
    stats["tables_split"] += len(chunks) > 1
    return chunks


def structure_aware(
    page: Page, tok: Tokenizer, budget: int, overlap: int, context: bool = False, stats: Counter[str] | None = None
) -> list[Chunk]:
    return (
        text_chunks(page.page_id, page.pre, tok, budget, overlap)
        + table_chunks(page, tok, budget, context, stats)
        + text_chunks(page.page_id, page.post, tok, budget, overlap)
    )


def chunk_page(name: str, page: Page, tok: Tokenizer, budget: int, stats: Counter[str] | None = None) -> list[Chunk]:
    """The chunker called `name` in settings.CHUNKERS, at `budget`, with the overlap the settings give."""
    overlap = settings.overlap(budget)
    if name == "fixed":
        return fixed_size(page, tok, budget, overlap)
    if name == "recursive":
        return recursive(page, tok, budget, overlap)
    if name == "structure":
        return structure_aware(page, tok, budget, overlap, context=False, stats=stats)
    if name == "structure+context":
        return structure_aware(page, tok, budget, overlap, context=True, stats=stats)
    raise ValueError(f"unknown chunker {name}")
