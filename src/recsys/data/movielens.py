"""MovieLens 25M loader (primary dataset).

Canonical source: https://grouplens.org/datasets/movielens/ -- ml-25m.zip, plus the
IMLoLens implicit-feedback sidecar (views, plays, rating skips) distributed with it.

Working glue here: parsing ml-25m CSV files into the canonical interaction frame
(user_id, item_id, timestamp, rating, kind). Downloading is intentionally manual
(license + size); `require_local_copy` raises with the URL instead of fetching.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.types import INTERACTION_COLUMNS

MOVIELENS_URL = "https://grouplens.org/datasets/movielens/"


def require_local_copy(ml_dir: Path, filename: str) -> Path:
    """Return path to a dataset file or raise with the canonical download page."""
    path = Path(ml_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download ml-25m.zip from {MOVIELENS_URL} "
            f"and unpack it under the configured RECSYS_DATA_DIR."
        )
    return path


def load_ratings(ml_dir: Path, kinds: tuple[str, ...] = ("explicit",)) -> pd.DataFrame:
    """Load explicit ratings; optionally include IMLoLens implicit tables.

    Args:
        ml_dir: unpacked ml-25m directory.
        kinds: subset of {"explicit", "view", "play", "skip"}. "view"/"play"/"skip"
            require the IMLoLens sidecar CSVs shipped with ml-25m
            (views.csv, plays.csv, rating_skips.csv).

    Returns:
        DataFrame with columns INTERACTION_COLUMNS, sorted by (user_id, timestamp).
    """
    frames: list[pd.DataFrame] = []
    if "explicit" in kinds:
        r = pd.read_csv(require_local_copy(ml_dir, "ratings.csv"))
        r = r.rename(columns={"movieId": "item_id"})[["userId", "item_id", "timestamp", "rating"]]
        r = r.rename(columns={"userId": "user_id"})
        r["kind"] = "explicit"
        frames.append(r)
    sidecar_names = {"view": "views.csv", "play": "plays.csv", "skip": "rating_skips.csv"}
    for kind in kinds:
        if kind == "explicit":
            continue
        path = Path(ml_dir) / sidecar_names[kind]
        if not path.exists():  # sidecar optional: degrade to explicit-only
            continue
        s = pd.read_csv(path).rename(columns={"movieId": "item_id", "userId": "user_id"})
        cols = [c for c in ("user_id", "item_id", "timestamp", "rating") if c in s.columns]
        s = s[cols].copy()
        if "rating" not in s.columns:
            s["rating"] = pd.NA
        s["kind"] = kind
        frames.append(s)
    out = pd.concat(frames, ignore_index=True)[INTERACTION_COLUMNS]
    out["timestamp"] = out["timestamp"].astype("float64")
    return out.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def load_movies(ml_dir: Path) -> pd.DataFrame:
    """Item metadata: item_id, title, genres (pipe-separated)."""
    m = pd.read_csv(require_local_copy(ml_dir, "movies.csv")).rename(columns={"movieId": "item_id"})
    return m[["item_id", "title", "genres"]]


def user_sequences(ratings: pd.DataFrame) -> dict[int, list[int]]:
    """Per-user item id sequences in ascending time order (for item2vec/SGNS)."""
    ordered = ratings.sort_values(["user_id", "timestamp"])
    return {int(u): g["item_id"].astype(int).tolist() for u, g in ordered.groupby("user_id")}
