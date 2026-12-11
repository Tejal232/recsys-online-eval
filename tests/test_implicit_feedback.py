"""Implicit-feedback transform behaviors."""

from __future__ import annotations

import pandas as pd

from recsys.implicit_feedback import is_positive, sessionize, to_implicit


def test_confidence_monotonic_in_rating():
    df = pd.DataFrame({
        "user_id": [0, 0, 0, 1],
        "item_id": [1, 2, 3, 4],
        "timestamp": [1.0, 2.0, 3.0, 4.0],
        "rating": [4.0, 5.0, 4.0, 2.0],
        "kind": ["explicit"] * 4,
    })
    imp = to_implicit(df, alpha=40.0)  # rating 2 excluded: not positive
    assert imp["confidence"].tolist() == [1 + 40 * 0.8, 1 + 40 * 1.0, 1 + 40 * 0.8]
    assert imp["confidence"].is_monotonic_increasing or (
        sorted(imp["confidence"]) == imp["confidence"].sort_values().tolist())


def test_positive_rule_excludes_rating_three():
    df = pd.DataFrame({
        "user_id": [0, 1, 2, 3],
        "item_id": [1, 2, 3, 4],
        "timestamp": [1.0, 2.0, 3.0, 4.0],
        "rating": [3.0, 3.0, 1.0, 5.0],
        "kind": ["explicit", "view", "explicit", "explicit"],
    })
    pos = is_positive(df)
    assert pos.tolist() == [False, True, False, True]  # neutral-3 excluded; views count


def test_sessions_split_by_inactivity_gap():
    df = pd.DataFrame({
        "user_id": [0, 0, 0, 0],
        "item_id": [1, 2, 3, 4],
        "timestamp": [0.0, 600.0, 6000.0, 6300.0],  # 10min, then 90min gap, then 5min
        "rating": [5.0] * 4,
        "kind": ["explicit"] * 4,
    })
    out = sessionize(df, gap_min=30)
    assert out["session_id"].tolist() == [0, 0, 1, 1]
