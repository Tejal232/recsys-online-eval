"""Offline ranking metrics. All thresholds elsewhere are TARGETS, not results."""

from __future__ import annotations

import numpy as np


def hit_rate_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return float(any(int(i) in relevant for i in ranked[:k]))


def recall_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for i in ranked[:k] if int(i) in relevant)
    return hits / len(relevant)


def dcg_at_k(ranked: np.ndarray, gains: dict[int, float], k: int) -> float:
    return sum(gains.get(int(i), 0.0) / np.log2(pos + 2) for pos, i in enumerate(ranked[:k]))


def ndcg_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    """Binary relevance NDCG@k (gains 1 for relevant, 0 otherwise)."""
    gains = {int(i): 1.0 for i in relevant}
    ideal = sorted(gains, key=lambda i: -gains[i])[:k]
    idcg = dcg_at_k(np.asarray(ideal), gains, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(np.asarray(ranked), gains, k) / idcg


def mean_over_users(
    per_user: dict[int, tuple[list[int], set[int]]], metric, k: int
) -> float:
    """per_user: user_id -> (ranked item ids, relevant item ids)."""
    if not per_user:
        return 0.0
    return float(np.mean([metric(np.asarray(r), rel, k) for r, rel in per_user.values()]))
