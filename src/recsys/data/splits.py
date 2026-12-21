"""Strict temporal splitting and cohort masks.

Leakage rules (docs/architecture.md sec. 1): a row may enter train only if its
timestamp precedes every row in test/val for the same user. These functions are
the single source of truth for split construction and are unit-tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_leave_last_out(
    interactions: pd.DataFrame,
    n_test: int = 1,
    n_val: int = 1,
) -> dict[str, pd.DataFrame]:
    """Per-user leave-last-out on time. Returns {"train","val","test","all"}.

    Users with fewer than n_test + n_val + 1 rows contribute only to train.
    """
    df = interactions.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    df["_rank_desc"] = df.groupby("user_id")["timestamp"].rank(
        method="first", ascending=False
    )
    test = df[df["_rank_desc"] <= n_test].drop(columns="_rank_desc")
    val = df[(df["_rank_desc"] > n_test) & (df["_rank_desc"] <= n_test + n_val)].drop(
        columns="_rank_desc"
    )
    train = df[df["_rank_desc"] > n_test + n_val].drop(columns="_rank_desc")
    return {"train": train, "val": val, "test": test, "all": df.drop(columns="_rank_desc")}


def cold_item_mask(
    interactions: pd.DataFrame,
    items: np.ndarray,
    reference_time: float,
    age_days: float = 1.0,
) -> np.ndarray:
    """Boolean mask: item has no train-split exposure within `age_days` before
    `reference_time`, or never appeared at all. Age is computed from first-seen
    timestamp so the mask uses train information only."""
    seen = interactions.groupby("item_id")["timestamp"].min()
    first = np.array([seen.get(int(i), np.inf) for i in items], dtype="float64")
    return (reference_time - first) < age_days * 86_400.0


def activity_deciles(interactions: pd.DataFrame, users: np.ndarray) -> np.ndarray:
    """Integer bucket 0-9 per user by train-interaction count (0 = inactive)."""
    counts = interactions.groupby("user_id").size().reindex(users, fill_value=0)
    ranks = counts.rank(pct=True).to_numpy()
    return np.clip((ranks * 10).astype(int), 0, 9)
