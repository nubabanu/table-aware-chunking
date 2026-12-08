# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Pages and questions from FinQA.

Every FinQA example is one question about one page of an annual report.
Several questions share a page (1147 test questions ask about 380 pages),
so pages are deduplicated by file name; the collection to search is every
page of all three splits, 2789 pages. A question's gold evidence is FinQA's
own `gold_inds`: table rows and sentences of its page.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tachunk import settings
from tachunk.document import Page, page_from_finqa
from tachunk.fetch import fetch_split

TABLE, TEXT, MIXED = "table", "text", "mixed"


@dataclass(frozen=True)
class Question:
    qid: str  # FinQA's id: the page's file name, a dash and a number
    split: str
    page_id: str
    text: str
    gold: tuple[str, ...]  # unit ids of the gold evidence, sorted
    evidence: str  # TABLE, TEXT or MIXED


def evidence_kind(gold: tuple[str, ...]) -> str:
    kinds = {uid.split("_")[0] for uid in gold}
    if kinds == {"table"}:
        return TABLE
    if kinds == {"text"}:
        return TEXT
    return MIXED


def build(examples: dict[str, list[dict[str, Any]]]) -> tuple[list[Page], list[Question], dict[str, Any]]:
    """Pages (sorted by id) and questions (in split and file order) from the raw FinQA examples of each split."""
    pages: dict[str, Page] = {}
    raw_pages: dict[str, tuple[list[str], list[list[str]], list[str]]] = {}
    questions: list[Question] = []
    counts: Counter[str] = Counter()
    for split, items in examples.items():
        for item in items:
            page_id = item["filename"]
            content = (item["pre_text"], item["table"], item["post_text"])
            if page_id in raw_pages:
                if raw_pages[page_id] != content:
                    raise ValueError(f"page {page_id} appears twice with different content")
            else:
                raw_pages[page_id] = content
                pages[page_id] = page_from_finqa(page_id, *content)
            units = {u.uid: u for u in pages[page_id].units()}
            gold = []
            for uid in item["qa"]["gold_inds"]:
                if uid in units:
                    gold.append(uid)
                else:  # a lone "." (see document.is_content), or FinQA's one invalid id "text_-1"
                    counts["gold_units_dropped"] += 1
            if not gold:
                counts["questions_dropped"] += 1
                continue
            gold_ids = tuple(sorted(gold, key=lambda u: (u.split("_")[0], int(u.split("_")[1]))))
            questions.append(
                Question(item["id"], split, page_id, item["qa"]["question"], gold_ids, evidence_kind(gold_ids))
            )
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError("question ids are not unique")
    summary = {
        "pages": len(pages),
        "questions": len(questions),
        "questions_by_split": dict(Counter(q.split for q in questions)),
        "pages_by_split": {s: len({q.page_id for q in questions if q.split == s}) for s in examples},
        "evidence_by_split": {s: dict(Counter(q.evidence for q in questions if q.split == s)) for s in examples},
        "gold_units_dropped": counts["gold_units_dropped"],
        "questions_dropped": counts["questions_dropped"],
    }
    return [pages[p] for p in sorted(pages)], questions, summary


def read_split(split: str, cache: Path) -> list[dict[str, Any]]:
    with open(fetch_split(split, cache), encoding="utf-8") as handle:
        data: list[dict[str, Any]] = json.load(handle)
        return data


def load(
    cache: Path = Path(settings.CACHE_DIR), splits: tuple[str, ...] = settings.SPLITS
) -> tuple[list[Page], list[Question], dict[str, Any]]:
    """Download (once) and check the FinQA files, then build pages and questions."""
    return build({split: read_split(split, cache) for split in splits})


def smoke_subset(pages: list[Page], questions: list[Question]) -> tuple[list[Page], list[Question]]:
    """A few test questions, their pages, and the first other test pages as distractors."""
    chosen = [q for q in questions if q.split == settings.PRIMARY_SPLIT][: settings.SMOKE_QUESTIONS]
    needed = {q.page_id for q in chosen}
    others = [p.page_id for p in pages if p.page_id not in needed][: settings.SMOKE_DISTRACTOR_PAGES]
    keep = needed | set(others)
    return [p for p in pages if p.page_id in keep], chosen


def fingerprint(pages: list[Page], questions: list[Question]) -> dict[str, str]:
    """SHA-256 of the derived pages and questions, so that a new run can show it used the same data."""

    def digest(rows: list[dict[str, Any]]) -> str:
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    return {
        "pages_sha256": digest([asdict(p) for p in pages]),
        "questions_sha256": digest([asdict(q) for q in questions]),
    }
