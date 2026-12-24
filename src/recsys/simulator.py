"""Feedback simulator: counterfactual impressions with computable propensities.

This is NOT a real online experiment. The hidden-utility choice model is ours;
what the simulator buys is *valid importance weights* (propensity is known by
construction) and reproducible A/B runs. Its three modeled pathologies --
position bias (explicit examination curve), feedback loop (closed-loop utility
updates), non-stationarity (drift) -- and their bounds are specified in
docs/evaluation-plan.md sec. 6.

Log schema (recsys.types.Impression): every slot carries
`propensity = P(item displayed) * theta[position]`, clipped at
Settings.propensity_clip, which is what IPS/SNIPS divide by.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from recsys.config import get_settings
from recsys.types import PolicyOutput


def _stream_offset(policy_id: str) -> int:
    """Per-policy RNG offset, stable across processes.

    Must not use ``hash()``: CPython salts str hashing per interpreter, so every
    run of ``make ab`` re-drew the same "seeded" logs and the seed-keyed report
    silently rewrote itself.
    """
    return int.from_bytes(hashlib.sha256(policy_id.encode("utf-8")).digest()[:4], "big") % 1000


class ServingPolicy(Protocol):
    def recommend(self, user_id: int, k: int) -> PolicyOutput: ...


def voting_examination(slate_size: int, shape: str = "linear") -> np.ndarray:
    """Joachims-style viewing probabilities, theta[0] = 1, monotone decreasing.

    shape="linear": 1/(1+pos) rescaled; shape="exp": exponential decay to ~0.05.
    Sensitivity sweeps over both shapes must not flip the A/B sign
    (evaluation-plan sec. 6.1).
    """
    pos = np.arange(slate_size, dtype=np.float64)
    theta = 0.85**pos if shape == "exp" else 1.0 / (1.0 + pos)
    theta = theta / theta[0]
    return np.maximum(theta, 0.02)


@dataclass
class SimulatorConfig:
    n_requests: int = 200_000
    examination_shape: str = "linear"
    closed_loop: bool = False
    retrain_every: int = 50_000
    loop_strength: float = 0.5  # how strongly exposure feeds back into utility
    drift: float = 0.0          # per-request utility random-walk sigma
    noise_temperature: float = 1.0
    seed: int = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class FeedbackSimulator:
    """Poisson-ish arrivals -> slate -> examine -> click. Deterministic per seed.

    Args:
        users, items: id pools the request stream samples from.
        train: interaction frame used to seed realistic hidden utilities
            (utility correlates with observed popularity, which is exactly the
            confound the counterfactual estimators must handle).
    """

    def __init__(self, users: np.ndarray, items: np.ndarray,
                 train: pd.DataFrame, cfg: SimulatorConfig | None = None) -> None:
        s = get_settings()
        self.cfg = cfg or SimulatorConfig(n_requests=s.sim_impressions // s.slate_size)
        self.users = np.asarray(users, dtype=np.int64)
        self.items = np.asarray(items, dtype=np.int64)
        rng = np.random.default_rng(self.cfg.seed)
        self.rng = rng
        counts = train.groupby("item_id").size().reindex(self.items, fill_value=0)
        pop_z = ((counts - counts.mean()) / (counts.std() + 1e-9)).to_numpy()
        self.utility = 0.8 * pop_z + rng.normal(0.0, 1.0, size=len(self.items))
        self._idx = {int(i): k for k, i in enumerate(self.items)}
        self.exposure = np.zeros(len(self.items))

    def _p_click(self, item_ids: np.ndarray, temperature: float) -> np.ndarray:
        u = np.array([self.utility[self._idx.get(int(i), 0)] for i in item_ids])
        base = (u - u.mean()) / (u.std() + 1e-9)
        return _sigmoid(1.2 * base / temperature)

    def run(self, policy: ServingPolicy, policy_id: str,
            request_users: np.ndarray | None = None) -> pd.DataFrame:
        """Simulate impressions under `policy`. Pass identical request_users for
        common random numbers across arms (paired variance reduction)."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + _stream_offset(policy_id))
        theta = voting_examination(get_settings().slate_size, cfg.examination_shape)
        clip = get_settings().propensity_clip
        rows: list[list] = []
        n = cfg.n_requests
        users = (request_users if request_users is not None
                 else rng.choice(self.users, size=n, replace=True))
        t = 0.0
        for req in range(n):
            t += rng.exponential(1.0)  # Poisson arrivals, logged for drift
            user = int(users[req])
            out = policy.recommend(user, len(theta))
            p_display = np.clip(np.asarray(out.propensities, dtype=np.float64), clip, 1.0)
            for pos in range(len(theta)):
                if pos >= len(out.items):
                    break
                item = int(out.items[pos])
                propensity = float(p_display[pos] * theta[pos])
                examined = rng.random() < theta[pos]
                p_choice = float(self._p_click(np.array([item]), cfg.noise_temperature)[0])
                clicked = bool(examined and rng.random() < p_choice)
                rows.append([req, user, item, pos, policy_id, propensity, clicked, t])
                self.exposure[self._idx.get(item, 0)] += clicked
            if cfg.closed_loop and (req + 1) % cfg.retrain_every == 0:
                z = (self.exposure - self.exposure.mean()) / (self.exposure.std() + 1e-9)
                self.utility += cfg.loop_strength * (z - self.utility)  # loop pathology
            if cfg.drift > 0.0:
                self.utility += rng.normal(0.0, cfg.drift, size=len(self.utility))
        return pd.DataFrame(rows, columns=[
            "request_id", "user_id", "item_id", "position",
            "policy_id", "propensity", "clicked", "sim_time",
        ])


def run_ab(policy_a: ServingPolicy, policy_b: ServingPolicy,
           sim: FeedbackSimulator, seed: int = 42) -> dict[str, object]:
    """Both arms see the same request stream (common random numbers).

    Returns {"log_a", "log_b", "estimates"} with SNIPS/IPS point estimates and a
    bootstrap CI on the difference from recsys.counterfactual.ab_estimate.
    """
    users = np.random.default_rng(seed).choice(sim.users, size=sim.cfg.n_requests, replace=True)
    log_a = sim.run(policy_a, "A", request_users=users)
    log_b = sim.run(policy_b, "B", request_users=users)
    from recsys.counterfactual import ab_estimate  # late import: estimators need logs

    return {"log_a": log_a, "log_b": log_b,
            "estimates": ab_estimate(log_a, log_b, seed=seed)}
