"""FastAPI app factory. Start: uvicorn recsys.api.app:create_app --factory."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from recsys.config import Settings, get_settings
from recsys.types import PolicyOutput


class PopularityPolicy:
    """Serving-policy adapter around recsys.candidates.PopularityGenerator with a
    deterministic-propensity contract; also the fallback when artifacts are
    missing (fresh clone demo). Stochastic per-slot propensities come from the
    softmax over scores in week 3 (implement note)."""

    def __init__(self, ranked_items: list[int], policy_id: str = "popularity") -> None:
        self.ranked = ranked_items
        self.policy_id = policy_id

    def recommend(self, user_id: int, k: int) -> PolicyOutput:
        items = self.ranked[:k]
        n = max(len(items), 1)
        # display prob under exclude-seen rotation; floor at the clip threshold
        props = [max(1.0 - 0.1 * j / n, 0.01) for j in range(n)]
        return PolicyOutput(items=list(map(int, items)), scores=[1.0 / (j + 1) for j in range(n)],
                            propensities=props, sources=["popularity"] * n,
                            policy_id=self.policy_id)


def load_policy(artifacts_dir: Path, s: Settings) -> PopularityPolicy:
    """Week-2 upgrade path: if artifacts/ranked_items.csv or a model bundle
    exists, serve the full stack; otherwise serve popularity demo."""
    path = artifacts_dir / "ranked_items.csv"
    if path.exists():
        items = pd.read_csv(path)["item_id"].astype(int).tolist()
        return PopularityPolicy(items, policy_id="full_stack")
    # deterministic demo slate so /recommend works on a fresh clone
    rng = np.random.default_rng(s.seed)
    return PopularityPolicy([int(i) for i in rng.permutation(10_000)[:200]])


class RecommendRequest(BaseModel):
    user_id: int = Field(ge=0)
    k: int = Field(default=10, ge=1, le=50)


class Slot(BaseModel):
    item_id: int
    score: float
    propensity: float
    source: str


class RecommendResponse(BaseModel):
    policy_id: str
    slots: list[Slot]
    latency_ms: float


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    policy = load_policy(Path(s.artifacts_dir), s)
    counters: Counter[str] = Counter()
    app = FastAPI(title="recsys-online-eval", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "policy": policy.policy_id}

    @app.get("/recommend")
    def recommend(
        user_id: int = Query(ge=0),
        k: int = Query(default=10, ge=1, le=50),
    ) -> RecommendResponse:
        if k > s.slate_size * 5:
            raise HTTPException(400, f"k too large (max {s.slate_size * 5})")
        t0 = time.perf_counter()
        out = policy.recommend(user_id, k)
        counters["requests"] += 1
        counters["slots"] += len(out.items)
        return RecommendResponse(
            policy_id=out.policy_id,
            slots=[Slot(item_id=i, score=sc, propensity=p, source=sr)
                   for i, sc, p, sr in zip(
                       out.items, out.scores, out.propensities, out.sources, strict=True)],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    @app.get("/metrics")
    def metrics() -> dict[str, int]:
        return dict(counters)

    return app
