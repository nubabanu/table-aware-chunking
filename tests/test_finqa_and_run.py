# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import contextlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tachunk import finqa, report, run, settings
from tachunk.chunkers import chunk_page
from tachunk.tokens import WordTokenizer


def example(
    qid: str,
    page: str,
    gold: list[str],
    pre: tuple[str, ...] = ("first sentence .", "second sentence ."),
    post: tuple[str, ...] = ("after .",),
) -> dict[str, Any]:
    return {
        "id": qid,
        "filename": page,
        "pre_text": list(pre),
        "table": [["", "2015"], ["sales", "$ 5"], ["costs", "$ 3"]],
        "post_text": list(post),
        "qa": {"question": f"question {qid}?", "gold_inds": {g: "..." for g in gold}},
    }


def test_build_deduplicates_pages_and_keeps_finqa_evidence() -> None:
    data = {
        "train": [example("A/p1-1", "A/p1", ["table_1"]), example("A/p1-2", "A/p1", ["text_0", "table_2"])],
        "test": [example("B/p2-1", "B/p2", ["text_2"])],
    }
    pages, questions, summary = finqa.build(data)
    assert [p.page_id for p in pages] == ["A/p1", "B/p2"]
    assert [q.evidence for q in questions] == [finqa.TABLE, finqa.MIXED, finqa.TEXT]
    assert questions[1].gold == ("table_2", "text_0")
    assert summary["questions_by_split"] == {"train": 2, "test": 1}
    assert summary["pages_by_split"] == {"train": 1, "test": 1}


def test_build_refuses_a_page_that_changes() -> None:
    changed = example("A/p1-2", "A/p1", ["table_1"], pre=("other text .",))
    with pytest.raises(ValueError):
        finqa.build({"test": [example("A/p1-1", "A/p1", ["table_1"]), changed]})


def test_gold_units_on_a_lone_full_stop_are_dropped() -> None:
    item = example("A/p1-1", "A/p1", ["text_1", "table_1"], pre=("first .", "."))
    only_dot = example("A/p1-2", "A/p1", ["text_1"], pre=("first .", "."))
    _, questions, summary = finqa.build({"test": [item, only_dot]})
    assert [q.gold for q in questions] == [("table_1",)]
    assert summary["gold_units_dropped"] == 2 and summary["questions_dropped"] == 1


def test_smoke_subset_and_fingerprint() -> None:
    items = [example(f"P{i}-1", f"P{i}", ["table_1"]) for i in range(40)]
    pages, questions, _ = finqa.build({"test": items})
    small_pages, small_questions = finqa.smoke_subset(pages, questions)
    assert len(small_questions) == settings.SMOKE_QUESTIONS
    assert {q.page_id for q in small_questions} <= {p.page_id for p in small_pages}
    assert len(small_pages) == settings.SMOKE_QUESTIONS + settings.SMOKE_DISTRACTOR_PAGES
    assert finqa.fingerprint(pages, questions) == finqa.fingerprint(pages, questions)
    assert finqa.fingerprint(pages, questions) != finqa.fingerprint(small_pages, small_questions)


def test_top_chunks_orders_best_first_and_keeps_ties_in_chunk_order() -> None:
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    chunks = np.array([[0.5, 0.5], [1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32)
    assert run.top_chunks(queries, chunks, 3).tolist() == [[1, 0, 2], [3, 0, 2]]


def test_score_and_checks_on_a_small_collection() -> None:
    tok = WordTokenizer()
    pages, questions, _ = finqa.build(
        {"test": [example("A-1", "A", ["table_1"]), example("B-1", "B", ["text_0", "table_2"])]}
    )
    chunks, stats = run.chunk_collection(pages, "structure", 32, tok)
    assert stats["tables"] == 2
    coverage = run.check_chunks(pages, chunks, 32)
    assert coverage["units_never_whole"] == 0
    with pytest.raises(AssertionError):
        run.check_chunks(pages, chunks, 3)
    # A ranking that puts every chunk of the right page first.
    order = np.array([[i for i, c in enumerate(chunks) if c.page_id == q.page_id][:10] for q in questions])
    values = run.score(questions, chunks, order)
    assert values["recall@10"] == [1.0, 1.0]
    assert values["intact@10"] == [1.0, 0.0]  # the text and the table row of B are in different chunks


def test_write_result_keeps_valid_json(tmp_path: Path) -> None:
    result = {"config": "x", "means": {"test": {"recall@5": 0.5}}, "per_question": {"recall@5": [0.0, 1.0]}}
    path = tmp_path / "r.json"
    run.write_result(path, result)
    assert json.loads(path.read_text(encoding="utf-8")) == result


def test_every_configured_chunker_runs() -> None:
    pages, _, _ = finqa.build({"test": [example("A-1", "A", ["table_1"])]})
    for name in settings.CHUNKERS:
        for budget in settings.BUDGETS:
            assert chunk_page(name, pages[0], WordTokenizer(), budget, Counter())


def test_compare_writes_the_planned_comparisons(tmp_path: Path) -> None:
    from tachunk import compare

    questions: list[dict[str, Any]] = [
        {"id": f"q{i}", "split": "test" if i < 6 else "train", "page": f"p{i // 2}", "evidence": "table", "gold": []}
        for i in range(10)
    ]
    (tmp_path / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
    values = {"structure": [1.0] * 10, "fixed": [0.0, 1.0] * 5, "recursive": [1.0] * 10}
    for chunker, column in values.items():
        per_question = {m: column for m in settings.COMPARISON_METRICS}
        run.write_result(tmp_path / "e5-small" / f"{chunker}-256.json", {"per_question": per_question})
    rows = compare.run(tmp_path, "e5-small")
    names = {(r["comparison"], r["questions_set"], r["evidence"]) for r in rows}
    assert ("structure - fixed", "test", "all") in names and ("structure - recursive", "replication", "all") in names
    assert not any(r["comparison"].startswith("structure+context") for r in rows)  # that run is missing
    row = next(r for r in rows if r["comparison"] == "structure - fixed" and r["questions_set"] == "test")
    assert row["difference"] == 0.5 and row["questions"] == 6 and row["clusters"] == 3
    assert (row["questions_a_better"], row["questions_b_better"]) == (3, 0)
    tied = next(r for r in rows if r["comparison"] == "structure - recursive" and r["evidence"] == "all")
    assert tied["difference"] == 0 and not tied["resolved"]
    assert json.loads((tmp_path / "comparisons.json").read_text(encoding="utf-8"))["e5-small"] == rows


def test_report_tables_match_committed_readme() -> None:
    root = Path(__file__).resolve().parent.parent
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report.main(root / "results", settings.DEFAULT_EMBEDDER)
    readme = (root / "README.md").read_text(encoding="utf-8")
    blocks = [b.strip() for b in buf.getvalue().split("\n\n") if b.strip().startswith("|")]
    assert len(blocks) == 13
    for block in blocks:
        assert block in readme
