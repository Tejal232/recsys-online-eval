"""Candidate generator behaviors (numpy paths only; torch factories are slow-marked)."""

from __future__ import annotations

import numpy as np
import pytest

from recsys.candidates import (
    ALSCandidateGenerator,
    CandidatePool,
    CooccurPMIGenerator,
    PopularityGenerator,
)


def test_popularity_top_items_sorted_by_count(interactions):
    gen = PopularityGenerator(exclude_seen=False).fit(interactions)
    counts = interactions[interactions["rating"] >= 4]["item_id"].value_counts()
    top = gen.top_items(0, 5)
    assert list(top) == list(counts.index[:5])


def test_popularity_excludes_seen_items(interactions):
    gen = PopularityGenerator().fit(interactions)
    user = int(interactions["user_id"].iloc[0])
    seen = set(interactions[interactions["user_id"] == user]["item_id"].astype(int))
    top = gen.top_items(user, 5)
    assert seen.isdisjoint(set(int(i) for i in top))


def test_cooccur_pmi_returns_k_distinct_items(interactions):
    gen = CooccurPMIGenerator(window=20, dim=16).fit(interactions)
    top = gen.top_items(1, 8)
    assert len(top) == 8 and len(set(top.tolist())) == 8


def test_als_shapes_and_scores(interactions):
    gen = ALSCandidateGenerator(dim=8, reg=1.0, iters=3, seed=0).fit(interactions)
    pos = interactions[interactions["rating"] >= 4]
    # ALS sees only positive-feedback items/users; never-seen items are coldstart's job
    assert gen.user_factors is not None and gen.user_factors.shape[1] == 8
    assert gen.item_factors is not None
    assert gen.item_factors.shape[0] == pos["item_id"].nunique()
    assert gen.user_factors.shape[0] == pos["user_id"].nunique()
    items = gen.top_items(1, 5)
    scores = gen.scores_for(1, items)
    assert len(items) == 5 and np.isfinite(scores).all()


@pytest.mark.slow
def test_two_tower_builds_and_serves(interactions):
    pytest.importorskip("torch")
    from recsys.candidates import build_two_tower

    retriever = build_two_tower(interactions, dim=16, epochs=1, batch_size=256, seed=0)
    top = retriever.top_items(1, 5)
    assert len(top) == 5


@pytest.mark.slow
def test_item2vec_embeddings_finite(interactions):
    pytest.importorskip("torch")
    from recsys.candidates import build_item2vec
    from recsys.data.movielens import user_sequences

    result, loss = build_item2vec(user_sequences(interactions), dim=16, epochs=1, seed=0)
    assert np.isfinite(result.vectors).all() and loss > 0


def test_candidate_pool_dedupes_across_generators(interactions):
    pool = CandidatePool(
        [PopularityGenerator(), CooccurPMIGenerator(window=20, dim=16).fit(interactions)],
        quotas=[10, 10],
    ).fit(interactions)
    rows = pool.propose(2)
    assert rows["item_id"].is_unique
    assert set(rows["source"]) <= {"popularity", "cooccur_pmi"}
