"""End-to-end simulated A/B entry point (Makefile `ab` / compose `simulate` job).

Loads the real dataset when available; with --demo it generates synthetic
interactions so the whole pipeline runs with no download. Writes
reports/ab_<seed>.json with SNIPS/IPS estimates, CIs, power bounds, and the
bias audit. All thresholds quoted are TARGETS (docs/evaluation-plan.md).

Usage:
    python scripts/run_ab.py --demo [--n-requests 5000] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.bias import audit_report  # noqa: E402
from recsys.candidates import (  # noqa: E402
    ALSCandidateGenerator,
    CandidatePool,
    PopularityGenerator,
)
from recsys.config import get_settings  # noqa: E402
from recsys.counterfactual import detectable_lift  # noqa: E402
from recsys.data.splits import temporal_leave_last_out  # noqa: E402
from recsys.simulator import FeedbackSimulator, SimulatorConfig, run_ab  # noqa: E402
from recsys.types import PolicyOutput  # noqa: E402


class PoolPolicy:
    """Serve a CandidatePool by fused generator score; flat greedy propensities.

    Week-2 upgrade: slot the LearnedRanker in between propose() and the sort and
    make propensities softmax-based (see docs/architecture.md sec. 4/5).
    """

    def __init__(self, pool: CandidatePool, policy_id: str, display_prob: float = 0.9) -> None:
        self.pool = pool
        self.policy_id = policy_id
        self.display_prob = display_prob

    def recommend(self, user_id: int, k: int) -> PolicyOutput:
        rows = self.pool.propose(user_id).sort_values("gen_score", ascending=False)
        items = [int(i) for i in rows["item_id"].to_numpy()[:k]]
        scores = [float(s) for s in rows["gen_score"].to_numpy()[:k]]
        return PolicyOutput(items=items, scores=scores,
                            propensities=[self.display_prob] * len(items),
                            sources=[str(s) for s in rows["source"].to_numpy()[:k]],
                            policy_id=self.policy_id)


def demo_interactions(seed: int = 0, n_users: int = 60, n_items: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(n_users):
        k = int(rng.integers(5, 40))
        probs = 1.0 / np.arange(1, n_items + 1)
        probs /= probs.sum()
        items = rng.choice(n_items, size=k, p=probs)
        ts = np.sort(rng.uniform(1.6e9, 1.7e9, size=k))
        for it, t in zip(items, ts, strict=True):
            r = rng.choice([3.0, 4.0, 5.0], p=[0.2, 0.4, 0.4])
            rows.append([user, int(it), float(t), r, "explicit"])
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "rating", "kind"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="synthetic data, no download")
    ap.add_argument("--n-requests", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    s = get_settings()

    if args.demo:
        interactions = demo_interactions()
    else:
        from recsys.data.movielens import load_ratings
        interactions = load_ratings(s.data_dir / "ml-25m")

    parts = temporal_leave_last_out(interactions)
    train = parts["train"]
    users = train["user_id"].unique()
    items = train["item_id"].unique()

    policy_a = PoolPolicy(
        CandidatePool([PopularityGenerator()], quotas=[200]).fit(train), "popularity")
    als = ALSCandidateGenerator(dim=16, iters=5, seed=args.seed)
    policy_b = PoolPolicy(CandidatePool(
        [PopularityGenerator(), als],
        quotas=[60, 140]).fit(train), "pool_als")

    sim_cfg = SimulatorConfig(n_requests=args.n_requests, seed=args.seed)
    sim = FeedbackSimulator(users, items, train, sim_cfg)
    result = run_ab(policy_a, policy_b, sim, seed=args.seed)
    est = result["estimates"] if isinstance(result["estimates"], dict) else {}
    log_b = result["log_b"]

    head = {int(i) for i in train["item_id"].value_counts().index[:20]}
    report = {
        "config": {"seed": args.seed, **vars(sim_cfg), "demo": args.demo},
        "power": {"impressions_per_arm": args.n_requests * s.slate_size,
                  "detectable_lift_at_budget": detectable_lift(
                      args.n_requests * s.slate_size, s.baseline_ctr)},
        "estimates": est,
        # embeddings={} made ild_at_k a permanent 0.0, indistinguishable from the
        # "arm lists only duplicates" reading the README target invites.
        "bias_audit": audit_report(log_b, embeddings=als.item_vectors(), head=head,
                                   catalog=set(map(int, items))),
        "claim_bounds": "Simulated counterfactual estimate under stated propensities; "
                        "NOT a real online experiment (docs/evaluation-plan.md sec. 1).",
    }
    out_dir = Path(s.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ab_{args.seed}.json"
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
