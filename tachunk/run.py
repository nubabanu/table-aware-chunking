# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Chunk every page, embed the chunks, search with every question, and score the result. One file per configuration.

A configuration is one chunker at one budget. All configurations of a run
use the same pages, the same questions and the same query vectors, so that
only the chunking differs.
"""

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tachunk import finqa, metrics, settings
from tachunk.chunkers import Chunk, chunk_page
from tachunk.document import Page
from tachunk.fetch import load_model
from tachunk.finqa import Question
from tachunk.machine import Timer, cpu_busy_percent, describe
from tachunk.tokens import HuggingFaceTokenizer, Tokenizer

PER_QUESTION_DECIMALS = 4


def text_sha256(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def chunk_collection(pages: list[Page], chunker: str, budget: int, tok: Tokenizer) -> tuple[list[Chunk], Counter[str]]:
    chunks: list[Chunk] = []
    table_stats: Counter[str] = Counter()
    for page in pages:
        chunks += chunk_page(chunker, page, tok, budget, table_stats)
    return chunks, table_stats


def check_chunks(pages: list[Page], chunks: list[Chunk], budget: int) -> dict[str, int]:
    """Stop if a chunk is over the budget or a unit is in no chunk at all. Count the units no chunk holds whole."""
    over = [c for c in chunks if c.tokens > budget]
    if over:
        raise AssertionError(f"{len(over)} chunks are over the budget of {budget} tokens, e.g. {over[0].text[:80]!r}")
    full: dict[str, set[str]] = defaultdict(set)
    part: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        full[c.page_id] |= c.full
        part[c.page_id] |= c.part
    units = [(p.page_id, u.uid) for p in pages for u in p.units()]
    missing = [(p, u) for p, u in units if u not in part[p]]
    if missing:
        raise AssertionError(f"{len(missing)} units are in no chunk, e.g. {missing[0]}")
    return {
        "units": len(units),
        "units_never_whole": sum(u not in full[p] for p, u in units),
    }


def chunk_summary(chunks: list[Chunk], pages: list[Page]) -> dict[str, Any]:
    tokens = [c.tokens for c in chunks]
    return {
        "count": len(chunks),
        "per_page_mean": len(chunks) / len(pages),
        "tokens_mean": statistics.fmean(tokens),
        "tokens_median": statistics.median(tokens),
        "tokens_max": max(tokens),
        "tokens_total": sum(tokens),
        "sha256": text_sha256([c.page_id + "\x01" + c.text for c in chunks]),
    }


def encode(model: Any, texts: list[str]) -> npt.NDArray[np.float32]:
    import torch

    with torch.inference_mode():
        encoded = model.encode(
            texts,
            batch_size=settings.ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(encoded, dtype=np.float32)


def cached_encode(model: Any, texts: list[str], path: Path) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
    """Encode `texts`, or read the vectors stored for exactly these texts. Returns vectors and timing."""
    meta_path = path.with_suffix(".json")
    sha = text_sha256(texts)
    if path.exists() and meta_path.exists():
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["texts_sha256"] == sha:
            return np.asarray(np.load(path), dtype=np.float32), meta | {"from_cache": True}
    busy = cpu_busy_percent()
    with Timer() as timer:
        vectors = encode(model, texts)
    meta = {
        "texts_sha256": sha,
        "texts": len(texts),
        "encode_seconds": timer.seconds,
        "texts_per_second": len(texts) / timer.seconds,
        "cpu_busy_percent_before": busy,
        "encoded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return vectors, meta | {"from_cache": False}


def top_chunks(
    query_vectors: npt.NDArray[np.float32], chunk_vectors: npt.NDArray[np.float32], depth: int
) -> npt.NDArray[np.intp]:
    """Indices of the `depth` best chunks per query, best first; equal scores keep the chunk order."""
    rows: list[npt.NDArray[np.intp]] = []
    for start in range(0, len(query_vectors), settings.SEARCH_BATCH_SIZE):
        scores = query_vectors[start : start + settings.SEARCH_BATCH_SIZE] @ chunk_vectors.T
        rows.append(np.argsort(-scores, axis=1, kind="stable")[:, :depth])
    return np.concatenate(rows)


def question_groups(questions: list[Question]) -> dict[str, list[int]]:
    """The primary set (test split) and the replication set (all other splits), as positions in `questions`."""
    groups = {
        settings.PRIMARY_SPLIT: [i for i, q in enumerate(questions) if q.split == settings.PRIMARY_SPLIT],
        "replication": [i for i, q in enumerate(questions) if q.split != settings.PRIMARY_SPLIT],
    }
    return {name: positions for name, positions in groups.items() if positions}


def means(per_question: dict[str, list[float]], positions: list[int]) -> dict[str, float]:
    return {m: float(np.mean([values[i] for i in positions])) for m, values in per_question.items()}


def score(
    questions: list[Question], chunks: list[Chunk], order: npt.NDArray[np.integer[Any]]
) -> dict[str, list[float]]:
    by_page: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_page[c.page_id].append(c)
    per_question: dict[str, list[float]] = defaultdict(list)
    for q, row in zip(questions, order, strict=True):
        ranked = [chunks[int(i)] for i in row]
        values = metrics.question_metrics(ranked, by_page[q.page_id], q.page_id, frozenset(q.gold), settings.KS)
        for name, value in values.items():
            per_question[name].append(round(value, PER_QUESTION_DECIMALS))
    return dict(per_question)


def write_result(path: Path, result: dict[str, Any]) -> None:
    """Indented JSON, except that each per-question list stays on one line (the files stay readable and small)."""
    rest = {k: v for k, v in result.items() if k != "per_question"}
    opening = json.dumps(rest, indent=1)[: -len("\n}")] + ",\n" if rest else "{\n"
    lists = ",\n".join(f'  "{m}": {json.dumps(values)}' for m, values in result["per_question"].items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(opening + ' "per_question": {\n' + lists + "\n }\n}\n", encoding="utf-8", newline="\n")


def write_questions(out: Path, questions: list[Question]) -> None:
    rows = [
        {"id": q.qid, "split": q.split, "page": q.page_id, "evidence": q.evidence, "gold": list(q.gold)}
        for q in questions
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "questions.json").write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8", newline="\n")


def write_manifest(
    out: Path,
    embedder_key: str,
    data_summary: dict[str, Any],
    fingerprint: dict[str, str],
    runs: dict[str, Any],
    smoke: bool,
) -> None:
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    model = settings.embedder(embedder_key)
    manifest.update(
        {
            "data": {
                "source": settings.FINQA_REPO,
                "commit": settings.FINQA_COMMIT,
                "licence": "MIT (LICENSE in the FinQA repository)",
                "files": {split: {"path": p, "sha256": s} for split, (p, s) in settings.FINQA_FILES.items()},
                "licence_file_sha256": settings.FINQA_LICENCE_FILE[1],
                "derived": data_summary | fingerprint,
                "smoke": smoke,
            },
            "settings": {
                "budgets": list(settings.BUDGETS),
                "overlap": {str(b): settings.overlap(b) for b in settings.BUDGETS},
                "context_limit": {str(b): b // settings.CONTEXT_SHARE for b in settings.BUDGETS},
                "separators": list(settings.SEPARATORS),
                "chunkers": list(settings.CHUNKERS),
                "comparisons": [list(c) for c in settings.COMPARISONS],
                "comparisons_added_after_the_run": [list(c) for c in settings.EXTRA_COMPARISONS],
                "comparison_metrics": list(settings.COMPARISON_METRICS),
                "primary_split": settings.PRIMARY_SPLIT,
                "ks": list(settings.KS),
                "seed": settings.SEED,
                "bootstrap_samples": settings.BOOTSTRAP_SAMPLES,
                "permutations": settings.PERMUTATIONS,
            },
            "machine": describe(),
        }
    )
    manifest.setdefault("embedders", {})[embedder_key] = {
        "repo": model.repo,
        "revision": model.revision,
        "query_prefix": model.query_prefix,
        "passage_prefix": model.passage_prefix,
        "runs": manifest.get("embedders", {}).get(embedder_key, {}).get("runs", {}) | runs,
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")


def run(
    embedder_key: str = settings.DEFAULT_EMBEDDER,
    chunkers: tuple[str, ...] = settings.CHUNKERS,
    budgets: tuple[int, ...] = settings.BUDGETS,
    out: Path = Path(settings.RESULTS_DIR),
    cache: Path = Path(settings.CACHE_DIR),
    smoke: bool = False,
) -> None:
    with Timer() as load_data:
        if smoke:
            pages, questions, _ = finqa.load(cache, (settings.PRIMARY_SPLIT,))
            pages, questions = finqa.smoke_subset(pages, questions)
            summary = {"pages": len(pages), "questions": len(questions)}
        else:
            pages, questions, summary = finqa.load(cache)
    fingerprint = finqa.fingerprint(pages, questions)
    print(f"{len(pages)} pages, {len(questions)} questions ({load_data.seconds:.0f} s)", flush=True)
    write_questions(out, questions)

    model = load_model(embedder_key)
    model_settings = settings.embedder(embedder_key)
    tok = HuggingFaceTokenizer(model.tokenizer)
    tag = "-smoke" if smoke else ""
    vectors_dir = cache / "vectors" / embedder_key
    query_vectors, query_meta = cached_encode(
        model, [model_settings.query_prefix + q.text for q in questions], vectors_dir / f"queries{tag}.npy"
    )
    groups = question_groups(questions)

    for budget in budgets:
        for chunker in chunkers:
            name = settings.config_name(chunker, budget)
            with Timer() as chunk_time:
                chunks, table_stats = chunk_collection(pages, chunker, budget, tok)
            coverage = check_chunks(pages, chunks, budget)
            summary_chunks = chunk_summary(chunks, pages)
            print(f"{name}: {len(chunks)} chunks, mean {summary_chunks['tokens_mean']:.0f} tokens", flush=True)
            chunk_vectors, encode_meta = cached_encode(
                model, [model_settings.passage_prefix + c.text for c in chunks], vectors_dir / f"{name}{tag}.npy"
            )
            with Timer() as search_time:
                order = top_chunks(query_vectors, chunk_vectors, max(settings.KS))
            per_question = score(questions, chunks, order)
            means_by_group = {g: means(per_question, positions) for g, positions in groups.items()}
            result: dict[str, Any] = {
                "config": name,
                "chunker": chunker,
                "budget": budget,
                "overlap": settings.overlap(budget),
                "embedder": {"key": embedder_key, "repo": model_settings.repo, "revision": model_settings.revision},
                "data": {"pages": len(pages), "questions": len(questions), "smoke": smoke} | fingerprint,
                "chunks": summary_chunks | coverage | {"tables": dict(table_stats)},
                "timing": {
                    "chunk_seconds": chunk_time.seconds,
                    "encode_seconds": encode_meta["encode_seconds"],
                    "chunks_per_second": encode_meta["texts_per_second"],
                    "tokens_per_second": summary_chunks["tokens_total"] / encode_meta["encode_seconds"],
                    "cpu_busy_percent_before_encode": encode_meta["cpu_busy_percent_before"],
                    "encode_from_cache": encode_meta["from_cache"],
                    "search_seconds": search_time.seconds,
                    "query_encode_seconds": query_meta["encode_seconds"],
                },
                "means": means_by_group,
                "means_by_evidence": {
                    g: {
                        kind: means(per_question, [i for i in positions if questions[i].evidence == kind])
                        for kind in (finqa.TABLE, finqa.TEXT, finqa.MIXED)
                        if any(questions[i].evidence == kind for i in positions)
                    }
                    for g, positions in groups.items()
                },
                "questions_file": "questions.json",
                "per_question": per_question,
            }
            write_result(out / embedder_key / f"{name}.json", result)
            primary = means_by_group.get(settings.PRIMARY_SPLIT, {})
            print(
                f"{name}: recall@5 {primary.get('recall@5', float('nan')):.3f}, intact@5 "
                f"{primary.get('intact@5', float('nan')):.3f}, nDCG@10 {primary.get('ndcg@10', float('nan')):.3f}; "
                f"encode {encode_meta['encode_seconds']:.0f} s",
                flush=True,
            )
            write_manifest(
                out,
                embedder_key,
                summary,
                fingerprint,
                {
                    name: {
                        "chunks": len(chunks),
                        "encode_seconds": encode_meta["encode_seconds"],
                        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                },
                smoke,
            )
