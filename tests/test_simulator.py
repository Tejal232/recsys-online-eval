"""Simulator determinism, position-bias monotonicity, propensity bookkeeping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.config import get_settings
from recsys.simulator import FeedbackSimulator, SimulatorConfig, voting_examination
from stub_policies import make_stub_policy  # tests helper


def test_examination_curve_monotone_decreasing():
    theta = voting_examination(10, shape="linear")
    assert theta[0] == pytest.approx(1.0)
    assert all(theta[i] >= theta[i + 1] for i in range(len(theta) - 1))
    assert (theta > 0).all()


def test_run_is_deterministic_with_seed(interactions):
    cfg = SimulatorConfig(n_requests=50, seed=11)
    sim = FeedbackSimulator(np.arange(10), np.arange(30), interactions.iloc[:0].assign(
        item_id=[]), cfg)  # empty train: utilities from noise only
    log1 = sim.run(make_stub_policy(30), "X")
    sim2 = FeedbackSimulator(np.arange(10), np.arange(30), pd.DataFrame(
        {"user_id": [], "item_id": [], "timestamp": [], "rating": [], "kind": []}), cfg)
    log2 = sim2.run(make_stub_policy(30), "X")
    pd.testing.assert_frame_equal(log1, log2)


def test_position_click_rate_decreases_with_position(interactions):
    cfg = SimulatorConfig(n_requests=4000, seed=5)
    pop = interactions.groupby("item_id").size().sort_values(ascending=False)
    policy = make_stub_policy(30, ranked=[int(i) for i in pop.index])
    sim = FeedbackSimulator(np.arange(10), np.arange(30), interactions, cfg)
    log = sim.run(policy, "A")
    ctr = log.groupby("position")["clicked"].mean()
    assert ctr.iloc[0] > ctr.iloc[-1]  # position bias is by construction visible


def test_logged_propensities_within_bounds(interactions):
    cfg = SimulatorConfig(n_requests=200, seed=3)
    sim = FeedbackSimulator(np.arange(10), np.arange(30), interactions, cfg)
    log = sim.run(make_stub_policy(30), "A")
    clip = get_settings().propensity_clip
    assert (log["propensity"] >= clip - 1e-12).all() and (log["propensity"] <= 1.0).all()
