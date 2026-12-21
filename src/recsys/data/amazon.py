"""Amazon Reviews 2023 loader (secondary / generalization check).

Canonical sources:
    https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html  (2014/2018 subsets)
    https://amazon-reviews-2023.github.io/                        (2023, Hou et al.)
    https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

Working glue: JSON-lines parsing into the canonical interaction frame, with the
2023 parent-ASIN convention and a verified-purchase column mapped to the
conversion-proxy label defined in the README labeling plan.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from recsys.types import INTERACTION_COLUMNS


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_reviews_jsonl(
    path: Path, max_rows: int | None = None, positive_rating: float = 4.0
) -> pd.DataFrame:
    """One category file -> canonical frame.

    Handles both schema generations: reviewTime/time (unix) and rating/sentiment.
    `verified` (bool) is kept as the conversion proxy per the labeling plan.
    """
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(iter_jsonl(path)):
        if max_rows is not None and i >= max_rows:
            break
        ts = rec.get("unixReviewTime")
        if ts is None:
            ts = rec.get("timestamp", 0)
        rows.append(
            {
                "user_id": rec.get("reviewerID") or rec.get("user_id"),
                # 2023 uses parent_asin for the catalog-level item id
                "item_id": rec.get("parent_asin") or rec.get("asin"),
                "timestamp": float(ts),
                "rating": float(rec.get("overall", rec.get("rating", 0.0))),
                "kind": "explicit",
                "verified": bool(rec.get("verified", False)),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df.reindex(columns=[*INTERACTION_COLUMNS, "verified"])
    df = df.astype({"user_id": "string", "item_id": "string", "rating": "float64"})
    return df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def core_filter(df: pd.DataFrame, min_user: int = 5, min_item: int = 5,
                iterations: int = 5) -> pd.DataFrame:
    """k-core style filtering, applied to any user/item column pairs."""
    out = df
    for _ in range(iterations):
        u = out.groupby("user_id")["item_id"].count()
        it = out.groupby("item_id")["item_id"].count()
        keep = out[out["user_id"].isin(u[u >= min_user].index)
                   & out["item_id"].isin(it[it >= min_item].index)]
        if len(keep) == len(out):
            break
        out = keep
    return out.reset_index(drop=True)
