# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The paired comparisons, written to comparisons.json.

settings.COMPARISONS were decided before the run; settings.EXTRA_COMPARISONS
were added after the first results and are marked "planned": false.

Every comparison uses the same questions on both sides and clusters them by
their page (see tachunk/stats.py). "Resolved" means that the clustered 95 %
interval excludes 0 and the clustered sign-flip test gives p < 0.05.
"""

import json
from pathlib import Path
from typing import Any

from tachunk import settings, stats


def load_results(folder: Path) -> dict[str, dict[str, Any]]:
    if not folder.exists():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}


def load_questions(out: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((out / "questions.json").read_text(encoding="utf-8"))
    return data


def primary_replication(splits: list[str]) -> dict[str, list[int]]:
    """Positions of the primary split and of every other split (the replication set).

    Empty groups are omitted. The retrieval run and the comparison report share this split.
    """
    found = {
        settings.PRIMARY_SPLIT: [i for i, split in enumerate(splits) if split == settings.PRIMARY_SPLIT],
        "replication": [i for i, split in enumerate(splits) if split != settings.PRIMARY_SPLIT],
    }
    return {name: positions for name, positions in found.items() if positions}


def paired(a: list[float], b: list[float], clusters: list[str]) -> dict[str, Any]:
    clustered = stats.bootstrap_interval(a, b, clusters, settings.BOOTSTRAP_SAMPLES, settings.SEED)
    independent = stats.bootstrap_interval(a, b, None, settings.BOOTSTRAP_SAMPLES, settings.SEED)
    p = stats.sign_flip_p(a, b, clusters, settings.PERMUTATIONS, settings.SEED)
    return {
        "questions": len(a),
        "clusters": clustered["clusters"],
        "mean_a": sum(a) / len(a),
        "mean_b": sum(b) / len(b),
        "difference": clustered["difference"],
        "ci95_clustered": [clustered["low"], clustered["high"]],
        "ci95_per_question": [independent["low"], independent["high"]],
        "p_clustered": p,
        "resolved": bool((clustered["low"] > 0 or clustered["high"] < 0) and p < 0.05),
        "questions_a_better": sum(x > y for x, y in zip(a, b, strict=True)),
        "questions_b_better": sum(x < y for x, y in zip(a, b, strict=True)),
    }


def run(out: Path = Path(settings.RESULTS_DIR), embedder: str = settings.DEFAULT_EMBEDDER) -> list[dict[str, Any]]:
    results = load_results(out / embedder)
    questions = load_questions(out)
    pages = [str(q["page"]) for q in questions]
    rows: list[dict[str, Any]] = []
    for budget in settings.BUDGETS:
        pairs = [(a, b, True) for a, b in settings.COMPARISONS] + [(a, b, False) for a, b in settings.EXTRA_COMPARISONS]
        for a, b, planned in pairs:
            name_a, name_b = settings.config_name(a, budget), settings.config_name(b, budget)
            if name_a not in results or name_b not in results:
                continue
            for group, positions in primary_replication([str(q["split"]) for q in questions]).items():
                subsets = {"all": positions}
                if group == settings.PRIMARY_SPLIT:  # the breakdown by evidence kind, on the primary set only
                    for kind in ("table", "text", "mixed"):
                        subsets[kind] = [i for i in positions if questions[i]["evidence"] == kind]
                for evidence, subset in subsets.items():
                    if not subset:
                        continue
                    for metric in settings.COMPARISON_METRICS:
                        x = [results[name_a]["per_question"][metric][i] for i in subset]
                        y = [results[name_b]["per_question"][metric][i] for i in subset]
                        rows.append(
                            {
                                "embedder": embedder,
                                "comparison": f"{a} - {b}",
                                "planned": planned,
                                "budget": budget,
                                "questions_set": group,
                                "evidence": evidence,
                                "metric": metric,
                            }
                            | paired(x, y, [pages[i] for i in subset])
                        )
    path = out / "comparisons.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[embedder] = rows
    path.write_text(json.dumps(existing, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rows
