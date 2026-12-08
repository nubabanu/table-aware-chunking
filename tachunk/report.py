# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Print the README tables from the result files. No figure in the README is typed in by hand.

python -m tachunk report [--out results] [--embedder e5-small]
"""

import json
from pathlib import Path
from typing import Any

from tachunk import settings
from tachunk.compare import load_results

BUSY = "not timed (CPU busy)"


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def points(value: float) -> str:
    return f"{100 * value:+.1f}"


def interval(low: float, high: float) -> str:
    return f"{100 * low:+.1f} to {100 * high:+.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def ordered(results: dict[str, dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    return [
        results[settings.config_name(c, budget)]
        for c in settings.CHUNKERS
        if settings.config_name(c, budget) in results
    ]


def quality_table(results: dict[str, dict[str, Any]], budget: int, group: str) -> str:
    rows = []
    for r in ordered(results, budget):
        m = r["means"][group]
        rows.append(
            [
                r["chunker"],
                str(r["chunks"]["count"]),
                f"{r['chunks']['tokens_mean']:.0f}",
                *(pct(m[f"recall@{k}"]) for k in settings.KS),
                pct(m["intact@5"]),
                pct(m["ndcg@10"]),
                pct(m["mrr@10"]),
                pct(m["page@5"]),
                pct(m["ceiling_recall"]),
                pct(m["ceiling_intact"]),
            ]
        )
    header = [
        "Chunker",
        "Chunks",
        "Mean tokens",
        *(f"Recall@{k}" for k in settings.KS),
        "Intact@5",
        "nDCG@10",
        "MRR@10",
        "Page@5",
        "Ceiling recall",
        "Ceiling intact",
    ]
    return table(header, rows)


def evidence_table(results: dict[str, dict[str, Any]], budget: int, group: str) -> str:
    rows = []
    for r in ordered(results, budget):
        by = r["means_by_evidence"][group]
        row = [r["chunker"]]
        for kind in ("table", "text", "mixed"):
            row += [pct(by[kind]["recall@5"]), pct(by[kind]["intact@5"])] if kind in by else ["-", "-"]
        rows.append(row)
    header = ["Chunker"]
    for kind in ("table", "text", "mixed"):
        header += [f"{kind}: Recall@5", f"{kind}: Intact@5"]
    return table(header, rows)


def comparison_table(rows: list[dict[str, Any]]) -> str:
    body = [
        [
            c["comparison"] + ("" if c.get("planned", True) else " (added after the run)"),
            str(c["budget"]),
            c["metric"],
            str(c["questions"]),
            str(c["clusters"]),
            points(c["difference"]),
            interval(*c["ci95_clustered"]),
            interval(*c["ci95_per_question"]),
            f"{c['p_clustered']:.4f}",
            "yes" if c["resolved"] else "no",
            f"{c['questions_a_better']} / {c['questions_b_better']}",
        ]
        for c in rows
    ]
    header = [
        "Comparison (A - B)",
        "Budget",
        "Metric",
        "Questions",
        "Pages",
        "Difference (points)",
        "95 % interval, by page",
        "95 % interval, per question",
        "p (by page)",
        "Resolved?",
        "Questions A better / B better",
    ]
    return table(header, body)


def timed(r: dict[str, Any]) -> bool:
    """Encoding times count only if the CPU was nearly idle when encoding started. Vectors read back from the
    cache keep the time measured when they were encoded."""
    return bool(r["timing"]["cpu_busy_percent_before_encode"] <= settings.TIMING_MAX_CPU_BUSY_PERCENT)


def cost_table(results: dict[str, dict[str, Any]]) -> str:
    """Chunk counts, tokens encoded and encoding time. The chunking time is in the result files but not shown:
    it is short, and one run of it was stretched by the machine going to sleep."""
    rows = []
    for budget in settings.BUDGETS:
        for r in ordered(results, budget):
            t, c = r["timing"], r["chunks"]
            ok = timed(r)
            rows.append(
                [
                    r["config"],
                    str(c["count"]),
                    f"{c['tokens_mean']:.0f}",
                    f"{c['tokens_median']:.0f} / {c['tokens_max']}",
                    f"{c['tokens_total'] / 1e6:.2f}",
                    f"{t['encode_seconds']:.0f}" if ok else BUSY,
                    f"{t['chunks_per_second']:.1f}" if ok else BUSY,
                    f"{t['tokens_per_second']:.0f}" if ok else BUSY,
                ]
            )
    header = [
        "Configuration",
        "Chunks",
        "Mean tokens",
        "Median / max tokens",
        "Tokens encoded (M)",
        "Encoding (s)",
        "Chunks/s",
        "Tokens/s",
    ]
    return table(header, rows)


def structure_table(results: dict[str, dict[str, Any]]) -> str:
    rows = []
    for budget in settings.BUDGETS:
        for r in ordered(results, budget):
            c, t = r["chunks"], r["chunks"]["tables"]
            structure = "tables" in t
            rows.append(
                [
                    r["config"],
                    f"{c['units_never_whole']} of {c['units']}",
                    str(t["tables_split"]) if structure else "-",
                    str(t.get("context_dropped", 0)) if structure and "context" in r["chunker"] else "-",
                    f"{t.get('rows_without_header', 0)} ({t.get('tables_with_rows_without_header', 0)})"
                    if structure
                    else "-",
                    str(t.get("rows_cut", 0)) if structure else "-",
                ]
            )
    header = [
        "Configuration",
        "Units no chunk holds whole",
        "Tables split into row groups",
        "Table pieces without the context sentence",
        "Rows that do not fit with the header (tables)",
        "Rows cut",
    ]
    return table(header, rows)


def main(out: Path = Path(settings.RESULTS_DIR), embedder: str = settings.DEFAULT_EMBEDDER) -> None:
    results = load_results(out / embedder)
    if not results:
        raise SystemExit(f"no results in {out / embedder}")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    comparisons = json.loads((out / "comparisons.json").read_text(encoding="utf-8")).get(embedder, [])
    derived = manifest["data"]["derived"]
    print(f"# {embedder}: {derived['pages']} pages, {derived['questions']} questions\n")
    print(json.dumps({k: derived[k] for k in derived if k not in ("pages", "questions")}, indent=1))
    group_names = list(next(iter(results.values()))["means"])
    for group in group_names:
        for budget in settings.BUDGETS:
            print(f"\n## Quality, {group} questions, budget {budget}\n")
            print(quality_table(results, budget, group))
    for group in group_names:
        main_rows = [c for c in comparisons if c["questions_set"] == group and c["evidence"] == "all"]
        print(f"\n## Comparisons, {group} questions\n")
        print(comparison_table(main_rows))
    primary = settings.PRIMARY_SPLIT
    for budget in settings.BUDGETS:
        print(f"\n## By kind of evidence, {primary} questions, budget {budget}\n")
        print(evidence_table(results, budget, primary))
    for kind in ("table", "text", "mixed"):
        rows = [c for c in comparisons if c["questions_set"] == primary and c["evidence"] == kind]
        if rows:
            print(f"\n## Comparisons, {primary} questions with {kind} evidence\n")
            print(comparison_table(rows))
    print("\n## Chunks and cost\n")
    print(cost_table(results))
    print("\n## What the chunkers did with the evidence units and tables\n")
    print(structure_table(results))
