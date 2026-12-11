"""Bias/diversity metric edge cases: Gini extremes, ILD, popularity-mass."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.bias import (
    cohort_ctr,
    coverage,
    gini,
    intra_list_diversity,
    popularity_mass,
)


def test_gini_uniform_is_zero():
    assert gini(np.full(100, 7.0)) == pytest.approx(0.0)


def test_gini_monopoly_approaches_one():
    x = np.zeros(100)
    x[-1] = 1000.0
    assert gini(x) == pytest.approx(1 - 1 / 100, rel=1e-6)


def test_gini_zero_exposure_catalog_counted():
    half_uniform = np.concatenate([np.zeros(50), np.ones(50)])
    assert gini(half_uniform) > 0.4  # unexposed items must inflate concentration


def test_ild_zero_for_duplicate_lists(embeddings):
    slates = [[3, 3, 3], [7, 7, 7]]
    assert intra_list_diversity(slates, embeddings) == pytest.approx(0.0)


def test_ild_positive_for_distinct_lists(embeddings):
    slates = [[1, 2, 3], [4, 5, 6]]
    assert intra_list_diversity(slates, embeddings) > 0.5  # random unit-space vectors


def test_popularity_mass_and_coverage():
    head = {0, 1, 2}
    slates = [[0, 1, 10, 11], [3, 4, 5, 6]]
    assert popularity_mass(slates, head) == pytest.approx(0.25)  # 2 of 8 slots
    assert coverage(slates, catalog=range(20)) == pytest.approx(8 / 20)


def test_cohort_ctr_groups_by_bucket():
    log = pd.DataFrame({
        "clicked": [1, 0, 0, 0],
        "propensity": [0.5, 0.5, 0.1, 0.1],
    })
    cohort = pd.Series(["cold", "cold", "mature", "mature"])
    out = cohort_ctr(log, cohort).set_index("cohort")
    assert out.loc["cold", "ctr"] == pytest.approx(0.5)
    assert out.loc["mature", "ctr"] == pytest.approx(0.0)
    assert out.loc["cold", "impressions"] == 2
