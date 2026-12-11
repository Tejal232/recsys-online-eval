"""Counterfactual estimators and power analysis. Math in docs/evaluation-plan.md.

Estimator weights w_i are importance ratios pi_target(a_i|x_i)/pi_log(a_i|x_i).
If the log has a `weight` column it is used directly; otherwise w = 1/propensity
for a uniform-exposure target with logged propensity
p_i = P(display) * theta[position], clipped at p_min: clipping trades a little
bias (reported by clip_mass) for bounded variance. IPS is unbiased under correct
propensities and overlap; SNIPS is consistent and lower variance. These are
implemented and unit-tested against synthetic logs with known ground truth --
if IPS does not recover the truth on a well-specified simulation, the
implementation, not the theory, is wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _weights(log: pd.DataFrame, clip: float) -> np.ndarray:
    if "weight" in log.columns:
        return log["weight"].to_numpy(dtype="float64")
    return 1.0 / np.clip(log["propensity"].to_numpy(dtype="float64"), clip, 1.0)


def clip_mass(log: pd.DataFrame, clip: float) -> float:
    """Share of impressions whose propensity was raised to the clip floor."""
    return float((log["propensity"] < clip).mean()) if len(log) else 0.0


def ips(log: pd.DataFrame, clip: float = 0.01) -> float:
    """Inverse propensity score: mean(w_i * clicked_i), w from `weight` column or
    1/propensity. Unbiased for V(target) = E_x[sum_a pi_t(a|x) mu(x,a)]."""
    w = _weights(log, clip)
    r = log["clicked"].to_numpy(dtype="float64")
    return float(np.mean(r * w)) if len(r) else 0.0


def snips(log: pd.DataFrame, clip: float = 0.01) -> float:
    """Self-normalized IPS (Hesterberg): ratio estimator, lower variance,
    consistent even if propensities are off by a constant factor."""
    w = _weights(log, clip)
    r = log["clicked"].to_numpy(dtype="float64")
    return float(np.sum(r * w) / np.sum(w)) if len(r) and np.sum(w) > 0 else 0.0


def replay(log_a: pd.DataFrame, policy_b, k: int = 10) -> dict[str, float]:
    """Cached-data replay of deterministic policy B on arm A's log (slot-level):
    for each request, score B's top choice only where A's log exposes it. Zero
    for unmatched requests biases the estimate toward A's exposure, so coverage
    is returned alongside the value.

    Returns {"replay": estimate over all requests, "replay_matched": estimate
    over matched requests only, "coverage": matched fraction}.
    """
    by_req = {int(req): g for req, g in log_a.groupby("request_id", sort=False)}
    total_all, total_matched, matched, n = 0.0, 0.0, 0, 0
    for _req, grp in by_req.items():
        out = policy_b.recommend(int(grp["user_id"].iloc[0]), k)
        if len(out.items) == 0:
            continue
        n += 1
        hit = grp[grp["item_id"] == int(out.items[0])]
        if len(hit):
            matched += 1
            total_all += float(hit["clicked"].iloc[0])
            total_matched += float(hit["clicked"].iloc[0])
    return {
        "replay": total_all / n if n else 0.0,
        "replay_matched": total_matched / matched if matched else 0.0,
        "coverage": matched / n if n else 0.0,
    }


def bootstrap_ci(diff_samples_fn, n: int, seed: int = 42, alpha: float = 0.05,
                 ) -> tuple[float, float]:
    """Generic percentile bootstrap. diff_samples_fn(i) -> scalar computed by the
    caller on bootstrap replicate i (caller-owned RNG for reproducibility);
    typically SNIPS(B) - SNIPS(A) on shared resampled indices."""
    vals = np.fromiter((diff_samples_fn(i) for i in range(n)), dtype=np.float64)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ab_estimate(log_a: pd.DataFrame, log_b: pd.DataFrame, clip: float = 0.01,
                rounds: int = 1000, seed: int = 42) -> dict[str, float]:
    """SNIPS difference with bootstrap CI on the impression index."""
    rng = np.random.default_rng(seed)
    a, b = log_a.reset_index(drop=True), log_b.reset_index(drop=True)
    wa, ra = _weights(a, clip), a["clicked"].to_numpy(np.float64)
    wb, rb = _weights(b, clip), b["clicked"].to_numpy(np.float64)

    def snips_from(idx: np.ndarray, w: np.ndarray, r: np.ndarray) -> float:
        denom = float(np.sum(w[idx]))
        return float(np.sum(r[idx] * w[idx]) / denom) if denom > 0 else 0.0

    n_a, n_b = len(a), len(b)
    diffs = np.empty(rounds)
    for i in range(rounds):
        ia, ib = rng.integers(0, n_a, n_a), rng.integers(0, n_b, n_b)
        diffs[i] = snips_from(ib, wb, rb) - snips_from(ia, wa, ra)
    point = snips_from(np.arange(n_b), wb, rb) - snips_from(np.arange(n_a), wa, ra)
    return {
        "snips_a": float(snips(a, clip)),
        "snips_b": float(snips(b, clip)),
        "ips_a": float(ips(a, clip)),
        "ips_b": float(ips(b, clip)),
        "lift_snips": point,
        "ci_lo": float(np.percentile(diffs, 2.5)),
        "ci_hi": float(np.percentile(diffs, 97.5)),
        "p_below_zero": float(np.mean(diffs <= 0.0)),
        "clip_mass_a": clip_mass(a, clip),
        "clip_mass_b": clip_mass(b, clip),
        "impressions_a": n_a,
        "impressions_b": n_b,
    }


def required_impressions_per_arm(p0: float, delta: float, alpha: float = 0.05,
                                 power: float = 0.80) -> float:
    """Two-proportion closed form: n = (z_{a/2}+z_{power})^2 (p0 q0 + p1 q1)/delta^2.
    Planning table in README/docs derives from this function; all outputs are
    TARGETS for experiment design, never results."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    p1 = min(max(p0 + delta, 1e-9), 1 - 1e-9)
    return float(np.ceil(z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / delta**2))


def detectable_lift(n_per_arm: float, p0: float, alpha: float = 0.05,
                    power: float = 0.80) -> float:
    """Inverse of required_impressions_per_arm via bisection (n is monotone in
    delta for small deltas): the smallest absolute lift resolvable at budget n."""
    lo, hi = 1e-6, 1.0 - p0 - 1e-6
    for _ in range(80):
        mid = (lo + hi) / 2
        if required_impressions_per_arm(p0, mid, alpha, power) > n_per_arm:
            lo = mid
        else:
            hi = mid
    return hi
