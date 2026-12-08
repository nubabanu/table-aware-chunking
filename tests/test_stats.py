# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest

from tachunk.stats import bootstrap_interval, cluster_totals, sign_flip_p


def test_a_constant_difference_has_an_interval_of_zero_width() -> None:
    result = bootstrap_interval([0.9, 0.5, 0.7], [0.6, 0.2, 0.4], samples=1000)
    assert result["difference"] == pytest.approx(0.3)
    assert result["low"] == pytest.approx(0.3) and result["high"] == pytest.approx(0.3)


def test_equal_systems() -> None:
    a = [0.0, 0.5, 1.0, 0.25]
    result = bootstrap_interval(a, a)
    assert result["difference"] == result["low"] == result["high"] == 0
    assert sign_flip_p(a, a) == 1


def test_interval_matches_the_normal_approximation() -> None:
    # 400 differences, half 1 and half 0: mean 0.5, standard error 0.025.
    a = [1.0, 0.0] * 200
    result = bootstrap_interval(a, [0.0] * 400, samples=20_000, seed=3)
    assert result["low"] == pytest.approx(0.5 - 1.96 * 0.025, abs=0.006)
    assert result["high"] == pytest.approx(0.5 + 1.96 * 0.025, abs=0.006)


def test_symmetric_noise_gives_an_interval_around_zero() -> None:
    a = [1.0, 0.0] * 40
    b = [0.0, 1.0] * 40
    result = bootstrap_interval(a, b)
    assert result["low"] < 0 < result["high"]
    assert sign_flip_p(a, b) > 0.5


def test_the_seed_makes_it_reproducible() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.random(60), rng.random(60)
    assert bootstrap_interval(a, b, seed=9) == bootstrap_interval(a, b, seed=9)
    assert sign_flip_p(a, b, seed=9) == sign_flip_p(a, b, seed=9)


def test_cluster_totals_weight_every_question_once() -> None:
    sums, sizes = cluster_totals([1.0, 1.0, 1.0, 0.0], [0.0] * 4, ["p", "p", "p", "q"])
    assert sorted(sums.tolist()) == [0.0, 3.0] and sorted(sizes.tolist()) == [1.0, 3.0]
    assert bootstrap_interval([1.0, 1.0, 1.0, 0.0], [0.0] * 4, ["p", "p", "p", "q"])["difference"] == 0.75


def test_clusters_widen_the_interval_when_questions_move_together() -> None:
    rng = np.random.default_rng(4)
    effect = np.repeat(rng.normal(0.05, 0.2, 25), 8)  # 25 pages with 8 questions each, all alike on a page
    pages = np.repeat([f"p{i}" for i in range(25)], 8)
    independent = bootstrap_interval(effect, np.zeros(200), seed=2)
    clustered = bootstrap_interval(effect, np.zeros(200), pages, seed=2)
    assert clustered["clusters"] == 25
    assert clustered["high"] - clustered["low"] > 2 * (independent["high"] - independent["low"])


def test_exact_sign_flip_by_hand() -> None:
    # Four clusters, all +1: only "all +" and "all -" are as extreme, 2 of 16 patterns.
    assert sign_flip_p([1.0] * 4, [0.0] * 4) == pytest.approx(2 / 16)
    # +1, +1, +1, -1: |sum| = 2. Patterns with |sum| >= 2: 2 * (1 + 4) = 10 of 16.
    assert sign_flip_p([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]) == pytest.approx(10 / 16)


def test_sign_flip_counts_clusters_not_questions() -> None:
    assert sign_flip_p([1.0] * 6, [0.0] * 6, ["x"] * 3 + ["y"] * 3) == pytest.approx(0.5)


def test_sampled_sign_flip_has_a_floor() -> None:
    assert sign_flip_p([1.0] * 40, [0.0] * 40, samples=5000) == pytest.approx(1 / 5001)


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError):
        bootstrap_interval([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        bootstrap_interval([], [])
    with pytest.raises(ValueError):
        sign_flip_p([1.0, 0.0], [0.0, 1.0], ["one label"])
