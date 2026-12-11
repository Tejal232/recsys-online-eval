"""Test helper: deterministic stub serving policies (no models needed)."""

from __future__ import annotations

from recsys.types import PolicyOutput


class StubPolicy:
    """Serves a fixed ranked list, exclude-seen off, flat propensities."""

    def __init__(self, n_items: int, ranked: list[int] | None = None,
                 propensity: float = 0.5) -> None:
        self.ranked = ranked if ranked is not None else list(range(n_items))
        self.propensity = propensity

    def recommend(self, user_id: int, k: int) -> PolicyOutput:
        items = self.ranked[:k]
        return PolicyOutput(
            items=[int(i) for i in items],
            scores=[1.0 / (j + 1) for j in range(len(items))],
            propensities=[self.propensity] * len(items),
            sources=["stub"] * len(items),
            policy_id="stub",
        )


def make_stub_policy(n_items: int, ranked: list[int] | None = None) -> StubPolicy:
    return StubPolicy(n_items, ranked=ranked)
