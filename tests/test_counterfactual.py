"""IPS/SNIPS unbiasedness on synthetic ground truth + power-analysis formulas.

These tests are the project's core claim to competence: the estimators must
recover known values on logs we can verify, before any A/B number is trusted.

Ground-truth model: contextual-bandit logs (x_i, a_i, r_i, p_i) with a_i ~ pi0,
r_i ~ Bern(mu(a_i)) and importance ratios w_i = pi1(a_i)/pi0(a_i) for a target
policy pi1. Truth V(pi1) = sum_a pi1(a) mu(a). Then:
    ips   = mean(w_i r_i)        -> V          (unbiased)
    snips = sum(w r)/sum(w)      -> V          (consistent, lower variance)
    mean(r) = V(pi0-ish raw CTR) -> biased     (the whole point of OPE)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.counterfactual import (
    ab_estimate,
    detectable_lift,
    ips,
    replay,
    required_impressions_per_arm,
    snips,
)

PI0 = np.array([0.6, 0.3, 0.1])   # logging policy over 3 actions
PI1 = np.array([0.2, 0.5, 0.3])   # target policy
MU = np.array([0.10, 0.30, 0.20])  # per-action click probability
TRUTH = float(np.dot(PI1, MU))    # V(pi1) = 0.23
RAW_PI0 = float(np.dot(PI0, MU))  # logged CTR = 0.17 (biased, 0.06 away)


def _synthetic_log(n_slots: int, seed: int) -> tuple[pd.DataFrame, float]:
    """Returns (logged impressions with weight+propensity, true V(pi1))."""
    rng = np.random.default_rng(seed)
    a = rng.choice(3, size=n_slots, p=PI0)
    w = PI1[a] / PI0[a]
    r = (rng.random(n_slots) < MU[a]).astype(float)
    log = pd.DataFrame({
        "clicked": r,
        "propensity": PI0[a],
        "weight": w,
        "request_id": np.arange(n_slots),
        "user_id": 0,
        "item_id": a,
        "position": 0,
    })
    return log, TRUTH


def test_ips_recovers_known_ground_truth():
    log, truth = _synthetic_log(300_000, seed=1)
    assert abs(ips(log, clip=0.01) - truth) < 0.02


def test_snips_recovers_known_ground_truth():
    log, truth = _synthetic_log(300_000, seed=2)
    assert abs(snips(log, clip=0.01) - truth) < 0.02


def test_raw_ctr_is_biased_when_logging_policy_is_not_uniform():
    log, truth = _synthetic_log(300_000, seed=3)
    naive = log["clicked"].mean()
    assert abs(naive - truth) > 0.02  # raw CTR tracks pi0's allocation, not V(pi1)
    assert abs(ips(log) - truth) < 0.02  # importance weighting corrects it


def test_ab_estimate_sign_and_ci_when_no_true_lift():
    a, _ = _synthetic_log(60_000, seed=4)
    b, _ = _synthetic_log(60_000, seed=5)
    est = ab_estimate(a, b, rounds=200, seed=4)
    assert est["ci_lo"] < 0 < est["ci_hi"]  # zero lift must fall inside CI


def test_replay_only_scores_requests_visible_in_log_a():
    log_a, _ = _synthetic_log(500, seed=6)

    class _FirstItemPolicy:
        def recommend(self, user_id: int, k: int):
            from recsys.types import PolicyOutput
            return PolicyOutput(items=[0], scores=[1.0], propensities=[1.0],
                                sources=["stub"], policy_id="b")

    out = replay(log_a, _FirstItemPolicy())
    matched = int((log_a["item_id"] == 0).groupby(log_a["request_id"]).max().sum())
    assert 0.0 <= out["coverage"] <= 1.0
    assert out["replay"] == pytest.approx(
        float(log_a[log_a["item_id"] == 0].groupby("request_id")["clicked"]
              .first().sum()) / len(log_a) if matched else 0.0, abs=1e-9)


def test_power_table_closed_form_values():
    # README/docs planning table derives from this exact formula:
    # p0=5%, alpha=.05 two-sided, power=.8
    assert required_impressions_per_arm(0.05, 0.01) == pytest.approx(8155, rel=0.05)
    assert required_impressions_per_arm(0.05, 0.005) == pytest.approx(31231, rel=0.05)
    assert required_impressions_per_arm(0.05, 0.002) == pytest.approx(189939, rel=0.05)


def test_detectable_lift_round_trips_with_budget():
    n = 1_000_000
    delta = detectable_lift(n, p0=0.05)
    assert required_impressions_per_arm(0.05, delta) <= n
    assert required_impressions_per_arm(0.05, delta * 0.9) > n  # smaller lift: infeasible
    assert delta < 0.001  # 1M impressions/arm resolves sub-0.1pt lifts
