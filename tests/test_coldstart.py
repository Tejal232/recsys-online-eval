"""Cold-start content fallback and exploration propensity logging."""

from __future__ import annotations

import numpy as np

from recsys.coldstart import ColdStartPolicy, GenreAffinity
from recsys.types import PolicyOutput


class _StubBase:
    def recommend(self, user_id: int, k: int) -> PolicyOutput:
        return PolicyOutput(items=list(range(k)), scores=[1.0] * k,
                            propensities=[0.9] * k, sources=["greedy"] * k,
                            policy_id="stub")


def test_genre_affinity_favors_matching_genres(interactions, movies):
    affinity = GenreAffinity().fit(interactions, movies)
    user = int(interactions["user_id"].iloc[0])
    recent = (interactions[interactions["user_id"] == user]
              .sort_values("timestamp")["item_id"].tolist())
    target_genre = movies.set_index("item_id").loc[recent[-1], "genres"].split("|")[0]
    matching = [int(r.item_id) for r in movies.itertuples() if target_genre in r.genres.split("|")]
    non = [int(r.item_id) for r in movies.itertuples() if target_genre not in r.genres.split("|")]
    assert affinity.score(user, matching[0]) > affinity.score(user, non[0])


def test_exploration_logs_positive_propensities(interactions, movies):
    affinity = GenreAffinity().fit(interactions, movies)
    cold = np.array([57, 58, 59])
    policy = ColdStartPolicy(_StubBase(), cold, affinity, epsilon=0.5, propensity_floor=0.01)
    out = policy.recommend(0, 10, rng=np.random.default_rng(1))
    assert all(p > 0 for p in out.propensities)
    explored = [i for i, s in zip(out.items, out.sources, strict=True) if s == "explore"]
    assert all(i in {57, 58, 59} for i in explored)


def test_epsilon_zero_keeps_base_items(interactions, movies):
    affinity = GenreAffinity().fit(interactions, movies)
    policy = ColdStartPolicy(_StubBase(), np.array([57, 58]), affinity, epsilon=0.0)
    out = policy.recommend(0, 5, rng=np.random.default_rng(2))
    assert out.items == list(range(5))
    assert all(s == "greedy" for s in out.sources)
