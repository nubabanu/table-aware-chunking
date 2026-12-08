# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Retrieval metrics for one question, computed on the ranked chunks.

A ranked chunk only needs `page_id`, `full` and `part` (see chunkers.Chunk).
An evidence unit counts as found in a chunk only if the chunk holds its
whole text (`full`): half a table row is not evidence. The `recall_any`
variant also counts a unit that is only partly in a chunk.
"""

import math
from collections.abc import Sequence
from typing import Protocol

from tachunk.document import HEADER_ID


class RankedChunk(Protocol):
    @property
    def page_id(self) -> str: ...

    @property
    def full(self) -> frozenset[str]: ...

    @property
    def part(self) -> frozenset[str]: ...


def found_units(
    ranked: Sequence[RankedChunk], page_id: str, gold: frozenset[str], k: int, field: str = "full"
) -> set[str]:
    found: set[str] = set()
    for chunk in ranked[:k]:
        if chunk.page_id == page_id:
            units = chunk.full if field == "full" else chunk.part
            found |= units & gold
    return found


def recall_at_k(
    ranked: Sequence[RankedChunk], page_id: str, gold: frozenset[str], k: int, field: str = "full"
) -> float:
    """Share of the gold evidence units that are in at least one of the first k chunks."""
    if not gold:
        raise ValueError("a question without gold evidence has no recall")
    return len(found_units(ranked, page_id, gold, k, field)) / len(gold)


def needed_for_intact(gold: frozenset[str]) -> frozenset[str]:
    """All gold units, plus the table header if any gold unit is a table row: a row is unreadable without it."""
    if any(uid.startswith("table_") for uid in gold):
        return gold | {HEADER_ID}
    return gold


def intact_at_k(ranked: Sequence[RankedChunk], page_id: str, gold: frozenset[str], k: int) -> float:
    """1 if one of the first k chunks holds all the gold evidence (and the header, for table rows), else 0."""
    needed = needed_for_intact(gold)
    return float(any(c.page_id == page_id and needed <= c.full for c in ranked[:k]))


def is_relevant(chunk: RankedChunk, page_id: str, gold: frozenset[str]) -> bool:
    """A chunk is relevant if it holds at least one whole gold evidence unit."""
    return chunk.page_id == page_id and bool(chunk.full & gold)


def ndcg_at_k(ranked: Sequence[RankedChunk], page_id: str, gold: frozenset[str], relevant: int, k: int = 10) -> float:
    """Binary nDCG: a relevant chunk at rank r is worth 1 / log2(r + 1); the ideal ranking puts all `relevant`
    relevant chunks of the collection first. If the chunker made no relevant chunk at all, the value is 0."""
    if relevant <= 0:
        return 0.0
    dcg = sum(1 / math.log2(r + 1) for r, c in enumerate(ranked[:k], start=1) if is_relevant(c, page_id, gold))
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(relevant, k) + 1))
    return dcg / ideal


def mrr_at_k(ranked: Sequence[RankedChunk], page_id: str, gold: frozenset[str], k: int = 10) -> float:
    for rank, chunk in enumerate(ranked[:k], start=1):
        if is_relevant(chunk, page_id, gold):
            return 1 / rank
    return 0.0


def page_hit_at_k(ranked: Sequence[RankedChunk], page_id: str, k: int) -> float:
    """1 if any of the first k chunks comes from the question's page, whatever it holds."""
    return float(any(c.page_id == page_id for c in ranked[:k]))


def ceilings(page_chunks: Sequence[RankedChunk], page_id: str, gold: frozenset[str]) -> dict[str, float]:
    """What a perfect ranking could reach with these chunks: the share of gold units that some chunk of the
    page holds whole, and whether some chunk holds all of them (with the header)."""
    return {
        "ceiling_recall": recall_at_k(page_chunks, page_id, gold, len(page_chunks)),
        "ceiling_intact": intact_at_k(page_chunks, page_id, gold, len(page_chunks)),
    }


def question_metrics(
    ranked: Sequence[RankedChunk],
    page_chunks: Sequence[RankedChunk],
    page_id: str,
    gold: frozenset[str],
    ks: Sequence[int],
) -> dict[str, float]:
    """Every metric of one question. `ranked` is the top of the ranking over the whole collection,
    `page_chunks` all chunks of the question's page."""
    relevant = sum(is_relevant(c, page_id, gold) for c in page_chunks)
    values = {}
    for k in ks:
        values[f"recall@{k}"] = recall_at_k(ranked, page_id, gold, k)
    for k in ks:
        values[f"intact@{k}"] = intact_at_k(ranked, page_id, gold, k)
    values["recall_any@5"] = recall_at_k(ranked, page_id, gold, 5, field="part")
    values["page@5"] = page_hit_at_k(ranked, page_id, 5)
    values["ndcg@10"] = ndcg_at_k(ranked, page_id, gold, relevant, 10)
    values["mrr@10"] = mrr_at_k(ranked, page_id, gold, 10)
    values.update(ceilings(page_chunks, page_id, gold))
    return values
