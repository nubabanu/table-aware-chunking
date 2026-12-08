# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math
from collections.abc import Iterable
from types import SimpleNamespace

import pytest

from tachunk.metrics import (
    ceilings,
    intact_at_k,
    mrr_at_k,
    ndcg_at_k,
    needed_for_intact,
    page_hit_at_k,
    question_metrics,
    recall_at_k,
)


def chunk(page: str, full: Iterable[str] = (), part: Iterable[str] = ()) -> SimpleNamespace:
    return SimpleNamespace(page_id=page, full=frozenset(full), part=frozenset(full) | frozenset(part))


GOLD = frozenset({"table_2", "text_4"})
RANKED = [
    chunk("other", ["table_2", "text_4"]),  # same unit names, wrong page: never counts
    chunk("P", ["text_1"], ["table_2"]),  # only part of a gold row
    chunk("P", ["table_0", "table_2"]),  # a gold row with its header
    chunk("P", ["text_4"]),
]


def test_recall_counts_whole_units_on_the_right_page_only() -> None:
    assert recall_at_k(RANKED, "P", GOLD, 1) == 0
    assert recall_at_k(RANKED, "P", GOLD, 2) == 0
    assert recall_at_k(RANKED, "P", GOLD, 3) == 0.5
    assert recall_at_k(RANKED, "P", GOLD, 4) == 1
    assert recall_at_k(RANKED, "P", GOLD, 2, field="part") == 0.5
    with pytest.raises(ValueError):
        recall_at_k(RANKED, "P", frozenset(), 3)


def test_intact_needs_all_evidence_and_the_header_in_one_chunk() -> None:
    assert needed_for_intact(GOLD) == GOLD | {"table_0"}
    assert needed_for_intact(frozenset({"text_1"})) == {"text_1"}
    assert intact_at_k(RANKED, "P", GOLD, 4) == 0  # found, but spread over two chunks
    together = [chunk("P", ["table_0", "table_2", "text_4"])]
    assert intact_at_k(together, "P", GOLD, 1) == 1
    no_header = [chunk("P", ["table_2", "text_4"])]
    assert intact_at_k(no_header, "P", GOLD, 1) == 0
    assert intact_at_k(no_header, "P", frozenset({"text_4"}), 1) == 1


def test_ndcg_by_hand() -> None:
    # Relevant chunks at ranks 3 and 4; three relevant chunks exist in the collection.
    dcg = 1 / math.log2(4) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, "P", GOLD, relevant=3) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(RANKED, "P", GOLD, relevant=3, k=2) == 0
    assert ndcg_at_k(RANKED, "P", GOLD, relevant=0) == 0
    perfect = [chunk("P", ["text_4"]), chunk("other")]
    assert ndcg_at_k(perfect, "P", GOLD, relevant=1) == 1


def test_mrr_and_page_hit() -> None:
    assert mrr_at_k(RANKED, "P", GOLD) == pytest.approx(1 / 3)
    assert mrr_at_k(RANKED, "P", GOLD, k=2) == 0
    assert page_hit_at_k(RANKED, "P", 1) == 0
    assert page_hit_at_k(RANKED, "P", 2) == 1


def test_ceilings_show_what_the_chunks_allow() -> None:
    page_chunks = [chunk("P", ["text_4"], ["table_2"])]
    assert ceilings(page_chunks, "P", GOLD) == {"ceiling_recall": 0.5, "ceiling_intact": 0.0}


def test_question_metrics_has_every_name_and_shares_only() -> None:
    values = question_metrics(RANKED, RANKED[1:], "P", GOLD, (1, 3, 5, 10))
    expected = {f"recall@{k}" for k in (1, 3, 5, 10)} | {f"intact@{k}" for k in (1, 3, 5, 10)}
    expected |= {"recall_any@5", "page@5", "ndcg@10", "mrr@10", "ceiling_recall", "ceiling_intact"}
    assert set(values) == expected
    assert all(0 <= v <= 1 for v in values.values())
    assert values["recall@10"] == 1 and values["ceiling_recall"] == 1
