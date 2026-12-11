"""Shared synthetic fixtures. CI runs only these; datasets are never downloaded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.types import INTERACTION_COLUMNS


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


@pytest.fixture(scope="session")
def interactions(rng: np.random.Generator) -> pd.DataFrame:
    """Zipfian-item, lognormal-activity synthetic feedback frame matching the
    canonical schema from recsys.data."""
    n_users, n_items = 40, 60
    item_probs = 1.0 / np.arange(1, n_items + 1)
    item_probs /= item_probs.sum()
    rows = []
    for user in range(n_users):
        k = int(rng.integers(3, 40))
        items = rng.choice(n_items, size=k, replace=True, p=item_probs)
        ts = np.sort(rng.uniform(1_600_000_000, 1_700_000_000, size=k))
        ratings = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=k, p=[.05, .05, .1, .35, .45])
        for it, t, r in zip(items, ts, ratings, strict=True):
            rows.append([user, int(it), float(t), float(r), "explicit"])
    return pd.DataFrame(rows, columns=INTERACTION_COLUMNS)


@pytest.fixture(scope="session")
def movies() -> pd.DataFrame:
    genres = ["Action|Comedy", "Drama", "Action|Thriller", "Documentary",
              "Comedy|Documentary", "Drama|Thriller"]
    return pd.DataFrame({
        "item_id": np.arange(60),
        "title": [f"Movie {i} ({2000 + i % 20})" for i in range(60)],
        "genres": [genres[i % len(genres)] for i in range(60)],
    })


@pytest.fixture(scope="session")
def embeddings() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(3)
    return {i: rng.normal(size=16) for i in range(60)}
