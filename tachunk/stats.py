# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Paired comparisons of two chunkers on the same questions.

Both functions take one value per question for chunker A and for chunker B,
in the same question order, and work on the differences A - B.

FinQA asks about three questions per page on average. Questions about the
same page are not independent: a chunker that cuts a page badly tends to
fail all of its questions. Both functions therefore take a cluster label per
question (its page) and resample or flip whole clusters. Without labels,
every question is its own cluster.
"""

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

Values = Sequence[float] | npt.NDArray[np.floating[Any]]
Clusters = Sequence[str] | npt.NDArray[Any]


def cluster_totals(
    a: Values, b: Values, clusters: Clusters | None = None
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per cluster: the sum of the differences A - B and the number of questions."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("a and b must be two lists of the same, non-zero length")
    difference = arr_a - arr_b
    if clusters is None:
        return difference, np.ones_like(difference)
    if len(clusters) != arr_a.size:
        raise ValueError("there must be one cluster label per question")
    _, label = np.unique(np.asarray(clusters), return_inverse=True)
    return (
        np.bincount(label, weights=difference).astype(np.float64),
        np.bincount(label).astype(np.float64),
    )


def bootstrap_interval(
    a: Values,
    b: Values,
    clusters: Clusters | None = None,
    samples: int = 10_000,
    seed: int = 42,
    level: float = 0.95,
) -> dict[str, Any]:
    """Mean difference A - B over all questions and its percentile bootstrap interval.

    Each bootstrap sample draws as many clusters as there are, with
    replacement, and takes the mean difference over the questions in them.
    """
    sums, sizes = cluster_totals(a, b, clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sums.size, size=(samples, sums.size))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return {
        "difference": float(sums.sum() / sizes.sum()),
        "low": float(low),
        "high": float(high),
        "level": level,
        "clusters": int(sums.size),
        "samples": samples,
    }


def sign_flip_p(
    a: Values,
    b: Values,
    clusters: Clusters | None = None,
    samples: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided p-value of the paired sign-flip test of "A and B are equally good".

    Under that hypothesis the sign of each cluster's summed difference is a
    coin toss. p is the share of sign patterns whose mean difference is at
    least as far from 0 as the observed one. Up to 16 clusters, all 2**n
    patterns are counted (exact); above, `samples` random patterns are drawn
    and the observed pattern counts as one of them, so p >= 1 / (samples + 1).
    """
    sums, sizes = cluster_totals(a, b, clusters)
    total = sizes.sum()
    observed = abs(sums.sum()) / total
    slack = 1e-12  # sums that are equal on paper may differ in the last bit
    if sums.size <= 16:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=sums.size)))
        return float(np.mean(np.abs(signs @ sums) / total >= observed - slack))
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(samples, sums.size))
    extreme = np.sum(np.abs(signs @ sums) / total >= observed - slack)
    return float((1 + extreme) / (samples + 1))
