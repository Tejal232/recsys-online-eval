"""Learned ranking over the fused candidate pool. See docs/architecture.md sec. 4.

FeatureBuilder is dataset-agnostic: it turns (user_id, candidate rows from
CandidatePool.propose) into a fixed-width float matrix. LearnedRanker is a small
NumPy MLP (tanh hidden, sigmoid output, Adam) so ranking works without torch in
CI; the torch variant is a stretch goal. Objective: click/no-click BCE, with an
optional BPR pairwise term (implement note in fit()).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "gen_score_norm",       # generator score, per-source min-max normalized
    "gen_rank_norm",        # 1 - rank/quota (position within its retriever)
    "item_pop_percentile",  # global popularity percentile [0,1]
    "item_novelty",         # 1 - exposure percentile [0,1] (anti-bias feature)
    "user_activity_log",    # log1p(train interactions) scaled
    "content_affinity",     # cosine to user's recent genres/metadata (0 if absent)
]


@dataclass
class RankState:
    """Precomputed training-split statistics the features depend on."""

    pop_percentile: dict[int, float] = field(default_factory=dict)
    exposure_percentile: dict[int, float] = field(default_factory=dict)
    user_activity: dict[int, float] = field(default_factory=dict)
    content_affinity: Any = None  # recsys.coldstart.GenreAffinity (duck-typed)

    @classmethod
    def from_interactions(cls, train: pd.DataFrame) -> RankState:
        counts = train.groupby("item_id").size()
        rank_pct = counts.rank(pct=True)
        users = np.log1p(train.groupby("user_id").size())
        return cls(
            pop_percentile={int(i): float(p) for i, p in rank_pct.items()},
            exposure_percentile={int(i): float(p) for i, p in rank_pct.items()},
            user_activity={int(u): float(v) for u, v in users.items()},
        )


class FeatureBuilder:
    name_width = len(FEATURE_NAMES)

    def __init__(self, state: RankState) -> None:
        self.state = state

    def build(self, user_id: int, candidates: pd.DataFrame) -> np.ndarray:
        """candidates: rows from CandidatePool.propose (item_id, source,
        gen_score, gen_rank). Returns (n_rows, len(FEATURE_NAMES))."""
        st = self.state
        n = len(candidates)
        X = np.zeros((n, self.name_width), dtype=np.float64)
        act = st.user_activity.get(int(user_id), 0.0)
        for j, row in enumerate(candidates.itertuples(index=False)):
            X[j, 0] = float(row.gen_score)
            X[j, 1] = 1.0 - min(float(row.gen_rank) / 100.0, 1.0)
            X[j, 2] = st.pop_percentile.get(int(row.item_id), 0.0)
            X[j, 3] = 1.0 - st.exposure_percentile.get(int(row.item_id), 0.0)
            X[j, 4] = act / 10.0
            if st.content_affinity is not None:
                X[j, 5] = float(st.content_affinity.score(user_id, int(row.item_id)))
        return X


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class LearnedRanker:
    """2-layer MLP (h=64) trained with Adam on BCE. Works, small, seedable.

    Implement in week 2: add BPR pairwise loss over (clicked, exposed-not-clicked)
    pairs from simulator logs; keep BCE as the fallback objective.
    """

    def __init__(self, hidden: int = 64, lr: float = 1e-2, epochs: int = 50,
                 seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, (FeatureBuilder.name_width, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.1, (hidden, 1))
        self.b2 = np.zeros(1)
        self.lr, self.epochs = lr, epochs
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._t = 0

    def _logits(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(X @ self.W1 + self.b1)
        return h @ self.W2 + self.b2, h

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z, _ = self._logits(X)
        return _sigmoid(z).ravel()

    def score(self, user_id: int, candidates: pd.DataFrame,
              builder: FeatureBuilder) -> np.ndarray:
        return self.predict_proba(builder.build(user_id, candidates))

    def fit(self, X: np.ndarray, y: np.ndarray) -> LearnedRanker:
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        y = y.astype(np.float64).reshape(-1, 1)
        for _ in range(self.epochs):
            z, h = self._logits(X)
            p = _sigmoid(z)
            m = max(X.shape[0], 1)
            dz = (p - y) / m
            delta_h = (dz @ self.W2.T) * (1 - h**2)
            grads = {
                "W2": h.T @ dz, "b2": dz.sum(axis=0),
                "W1": X.T @ delta_h, "b1": delta_h.sum(axis=0),
            }
            self._t += 1
            for k in params:
                g = grads[k]
                self._m.setdefault(k, np.zeros_like(g))
                self._v.setdefault(k, np.zeros_like(g))
                self._m[k] = 0.9 * self._m[k] + 0.1 * g
                self._v[k] = 0.999 * self._v[k] + 0.001 * g**2
                mhat = self._m[k] / (1 - 0.9**self._t)
                vhat = self._v[k] / (1 - 0.999**self._t)
                params[k] = params[k] - self.lr * mhat / (np.sqrt(vhat) + 1e-8)
            self.W1, self.b1, self.W2, self.b2 = (
                params["W1"], params["b1"], params["W2"], params["b2"]
            )
        return self
