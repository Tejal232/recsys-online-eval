"""Explicit -> implicit transforms. Single source of truth for what a "positive" is.

Labeling rules live here (README "Labeling plan"): kind in {view, play} or
rating >= positive_rating are positives; rating <= 2 negatives-with-view; 3 is
neutral and excluded from rewards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.config import Settings, get_settings


def is_positive(df: pd.DataFrame, threshold: float | None = None) -> pd.Series:
    """Boolean positive label per row per the labeling rules above."""
    thr = threshold if threshold is not None else get_settings().positive_rating
    implicit = df["kind"].isin(["view", "play"])
    explicit = df["rating"].fillna(0.0) >= thr
    return implicit | explicit


def to_implicit(
    df: pd.DataFrame, alpha: float | None = None, threshold: float | None = None
) -> pd.DataFrame:
    """Hu et al. (2008) implicit frame: preference p in {0,1}, confidence
    c = 1 + alpha * r on positives (rating 5 rescaled to 1). Returns only rows
    with p = 1, columns (user_id, item_id, confidence)."""
    a = alpha if alpha is not None else get_settings().als_alpha
    pos = df[is_positive(df, threshold)].copy()
    r = np.clip(pos["rating"].fillna(5.0).to_numpy(dtype="float64") / 5.0, 0.05, 1.0)
    pos["confidence"] = 1.0 + a * r
    return pos[["user_id", "item_id", "confidence"]].reset_index(drop=True)


def sessionize(df: pd.DataFrame, gap_min: int | None = None) -> pd.DataFrame:
    """Assign integer session_id by inactivity gap (default from Settings)."""
    gap_s = (gap_min if gap_min is not None else get_settings().session_gap_min) * 60
    out = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True).copy()
    dt = out.groupby("user_id")["timestamp"].diff()
    new_session = dt.isna() | (dt > gap_s)
    out["session_id"] = new_session.cumsum().astype("int64") - 1
    return out


def top_user_items(
    df: pd.DataFrame, n_users: int, min_items: int = 5, rng: np.random.Generator | None = None
) -> pd.DataFrame:
    """Subsample active users for quick laptop runs and CI fixtures."""
    counts = df.groupby("user_id").size()
    eligible = counts[counts >= min_items].index.to_numpy()
    if n_users < len(eligible):
        rng = rng or np.random.default_rng(0)
        eligible = rng.choice(eligible, size=n_users, replace=False)
    return df[df["user_id"].isin(eligible)].reset_index(drop=True)


def settings_snapshot(s: Settings) -> dict[str, float]:
    """Scalar knobs used in run metadata so results are reproducible."""
    return {
        "positive_rating": s.positive_rating,
        "als_alpha": s.als_alpha,
        "epsilon": s.epsilon,
        "slate_size": float(s.slate_size),
    }
