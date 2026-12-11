"""Shared typed structures passed between modules.

Implement note: pandas DataFrames carry interactions internally for vectorization;
these dataclasses define the *contract* at boundaries (API, simulator logs) so the
log schema matches what a real serving stack would emit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

InteractionKind = Literal["explicit", "view", "play", "skip"]

# Canonical interaction frame columns (see recsys.data loaders):
INTERACTION_COLUMNS = ["user_id", "item_id", "timestamp", "rating", "kind"]


@dataclass(frozen=True)
class Interaction:
    """One observed user-item event. rating is None for pure implicit events."""

    user_id: int
    item_id: int
    timestamp: float
    kind: InteractionKind
    rating: float | None = None


@dataclass(frozen=True)
class Impression:
    """One served slot. propensity = P(item displayed) * P(examine | position),

    computed by construction in the simulator and logged by the serving code in
    production mode. This is the row schema of the synthetic A/B log.
    """

    request_id: int
    user_id: int
    item_id: int
    position: int
    policy_id: str
    propensity: float
    clicked: bool


@dataclass(frozen=True)
class Suggestion:
    """A single item returned by /recommend with its logging metadata."""

    item_id: int
    score: float
    propensity: float
    source: str  # generator or "content" / "explore"


@dataclass(frozen=True)
class PolicyOutput:
    items: list[int]
    scores: list[float]
    propensities: list[float]
    sources: list[str]
    policy_id: str
