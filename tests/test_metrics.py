"""Ranking metric behaviors used by the offline harness (all TARGETS upstream)."""

from __future__ import annotations

import numpy as np
import pytest

from recsys.metrics import dcg_at_k, hit_rate_at_k, mean_over_users, ndcg_at_k, recall_at_k


def test_ndcg_is_one_for_perfect_ranking():
    ranked = np.array([10, 20, 30])
    assert ndcg_at_k(ranked, relevant={10, 20}, k=3) == 1.0


def test_ndcg_penalizes_late_relevance():
    relevant = {99}
    early = ndcg_at_k(np.array([99, 1, 2]), relevant, k=3)
    late = ndcg_at_k(np.array([1, 2, 99]), relevant, k=3)
    assert early > late


def test_recall_respects_relevant_set_size():
    ranked = np.array([1, 2, 3])
    assert recall_at_k(ranked, relevant={1, 2, 9}, k=3) == pytest.approx(2 / 3)


def test_dcg_discount_is_log2_position():
    assert dcg_at_k(np.array([5]), {5: 1.0}, k=1) == 1.0
    assert dcg_at_k(np.array([0, 5]), {5: 1.0}, k=2) == 1.0 / np.log2(3)


def test_mean_over_users_empty_is_zero():
    assert mean_over_users({}, recall_at_k, k=10) == 0.0
    assert hit_rate_at_k(np.array([1, 2]), set(), k=2) == 0.0
