"""Cold-start handling: content fallback + exploration with logged propensities.

Contract (docs/architecture.md sec. 5): every slot returned by ColdStartPolicy
carries the display probability the serving/simulation stack used, so IPS/SNIPS
remain valid for exploration traffic. Greedy slots get propensity_floor (they are
deterministic given the policy); exploration slots get epsilon / |cold set|.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from recsys.config import get_settings
from recsys.types import PolicyOutput

_STOP = re.compile(r"[^a-z0-9 ]+")


def _norm_title(title: str) -> set[str]:
    return set(_STOP.sub(" ", title.lower()).split())


@dataclass
class GenreAffinity:
    """Content scoring for items collaborative signals cannot see yet.

    score(user, item) = weighted Jaccard between the item's genre set and the
    user's recent genre histogram, plus a small TF-IDF-free title-token term.
    Fit on the TRAIN split only.
    """

    decay: float = 0.9
    user_hist: dict[int, dict[str, float]] = field(default_factory=dict)
    item_genres: dict[int, set[str]] = field(default_factory=dict)
    item_tokens: dict[int, set[str]] = field(default_factory=dict)

    def fit(self, interactions: pd.DataFrame, movies: pd.DataFrame) -> GenreAffinity:
        self.item_genres = {
            int(r.item_id): set(str(r.genres).split("|")) for r in movies.itertuples()
        }
        self.item_tokens = {
            int(r.item_id): _norm_title(re.sub(r"\(\d{4}\)$", "", str(r.title)).strip())
            for r in movies.itertuples()
        }
        tok_freq: dict[str, int] = {}
        for toks in self.item_tokens.values():
            for t in toks:
                tok_freq[t] = tok_freq.get(t, 0) + 1
        self._idf = {
            t: np.log(len(self.item_tokens) / (1 + c)) for t, c in tok_freq.items()
        }
        ordered = interactions.sort_values(["user_id", "timestamp"])
        for user, g in ordered.groupby("user_id"):
            hist: dict[str, float] = {}
            w = 1.0
            for item in reversed(g["item_id"].tolist()):  # recent items weigh more
                for genre in self.item_genres.get(int(item), set()):
                    if genre.lower() == "(no genres listed)":
                        continue
                    hist[genre] = hist.get(genre, 0.0) + w
                w *= self.decay
            self.user_hist[int(user)] = hist
        return self

    def score(self, user_id: int, item_id: int) -> float:
        hist = self.user_hist.get(int(user_id), {})
        genres = self.item_genres.get(int(item_id), set())
        genre_term = sum(hist.get(g, 0.0) for g in genres) / max(sum(hist.values()), 1e-9)
        tokens = self.item_tokens.get(int(item_id), set())
        idf = getattr(self, "_idf", {})
        token_term = float(np.mean([idf.get(t, 0.0) for t in tokens])) if tokens else 0.0
        return 0.8 * genre_term + 0.2 * min(token_term / 5.0, 1.0)


class ColdStartPolicy:
    """Wrap a base policy; cold items are scored by content, epsilon slots explore.

    base_policy(user_id, k) -> PolicyOutput is the serving interface used by
    both the API and the simulator. Implement note (week 3): make greedy
    propensities depend on the softmax over scores when switching from
    deterministic serving to stochastic logging.
    """

    def __init__(self, base_policy, cold_items: np.ndarray, affinity: GenreAffinity,
                 epsilon: float | None = None, propensity_floor: float = 0.01) -> None:
        self.base = base_policy
        self.cold_items = np.asarray(cold_items, dtype=np.int64)
        self.affinity = affinity
        self.epsilon = epsilon if epsilon is not None else get_settings().epsilon
        self.floor = max(propensity_floor, get_settings().propensity_clip)

    def recommend(self, user_id: int, k: int, rng: np.random.Generator) -> PolicyOutput:
        out = self.base.recommend(user_id, k)
        items, scores, props, sources = list(out.items), list(out.scores), [], []
        p_explore = self.epsilon / max(len(self.cold_items), 1)
        for j in range(k):
            if rng.random() < self.epsilon and len(self.cold_items) > 0:
                pick = int(rng.choice(self.cold_items))
                items[j] = pick
                scores[j] = self.affinity.score(user_id, pick)
                props.append(p_explore)
                sources.append("explore")
            else:
                props.append(max(1.0 - self.epsilon, self.floor))
                sources.append("greedy")
        return PolicyOutput(items=items, scores=scores, propensities=props,
                            sources=sources, policy_id=f"coldstart:{out.policy_id}")
