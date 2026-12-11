"""Ranker feature and learning behaviors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.ranker import FEATURE_NAMES, FeatureBuilder, LearnedRanker, RankState


def _toy_state_and_rows():
    state = RankState(
        pop_percentile={i: i / 10 for i in range(10)},
        exposure_percentile={i: i / 10 for i in range(10)},
        user_activity={0: 2.0},
    )
    rows = pd.DataFrame({
        "item_id": list(range(10)),
        "source": ["popularity"] * 10,
        "gen_score": np.linspace(1, 0, 10),
        "gen_rank": np.arange(10),
    })
    return state, rows


def test_feature_builder_row_width_matches_feature_names():
    state, rows = _toy_state_and_rows()
    X = FeatureBuilder(state).build(0, rows)
    assert X.shape == (len(rows), len(FEATURE_NAMES))
    assert np.isfinite(X).all()


def test_ranker_learns_separable_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURE_NAMES)))
    y = (X[:, 0] > 0).astype(float)  # one feature decides everything
    ranker = LearnedRanker(hidden=16, lr=0.05, epochs=200, seed=0).fit(X, y)
    acc = ((ranker.predict_proba(X) > 0.5) == y.astype(bool)).mean()
    assert acc > 0.85  # target in README; here it guards against broken backprop


def test_ranker_scores_align_with_candidates_length():
    state, rows = _toy_state_and_rows()
    builder = FeatureBuilder(state)
    scores = LearnedRanker(seed=0).score(0, rows, builder)
    assert len(scores) == len(rows) and scores.min() >= 0 and scores.max() <= 1
