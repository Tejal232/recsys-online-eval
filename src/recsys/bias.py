"""Popularity-bias and diversity audit. All thresholds are TARGETS (see README).

Reports exposure concentration (Gini), list diversity (intra-list distance over
item2vec/PMI embeddings), head-capture (popularity-mass), catalog coverage, and
per-cohort behavior. Runs on offline top-k outputs and on simulated logs
interchangeably: inputs are (slate, exposure-count) views.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def gini(exposures: np.ndarray) -> float:
    """Gini coefficient of exposure counts: 0 = uniform, 1 = monopolized by one
    item. Zero-exposure catalog items count (that is the point)."""
    x = np.sort(np.asarray(exposures, dtype=np.float64))
    n = len(x)
    total = x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2.0 * np.sum(np.arange(1, n + 1) * x)) / (n * total) - (n + 1.0) / n)


def intra_list_diversity(slates: Sequence[Sequence[int]],
                         embeddings: dict[int, np.ndarray]) -> float | None:
    """Mean over slates of mean pairwise cosine DISTANCE (1 - cos) among listed
    items. Duplicate items contribute 0 distance; missing embeddings are skipped.

    None means "never measured" (no slate had two embeddable items), which the
    README target of >= 0.6 would otherwise read as a maximally redundant arm.
    """
    per_slate: list[float] = []
    for slate in slates:
        vecs = [embeddings[int(i)] for i in slate if int(i) in embeddings]
        if len(vecs) < 2:
            continue
        m = np.stack(vecs)
        m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        sim = m @ m.T
        iu = np.triu_indices(len(m), k=1)
        per_slate.append(float(1.0 - sim[iu].mean()))
    return float(np.mean(per_slate)) if per_slate else None


def slates_from_log(log: pd.DataFrame, slate_size: int) -> list[list[int]]:
    return [g["item_id"].astype(int).tolist()
            for _, g in log.sort_values("position").groupby("request_id", sort=False)]


def popularity_mass(slates: Sequence[Sequence[int]], head: set[int]) -> float:
    """Share of all listed slots landing in `head` (e.g. global top-100 items)."""
    flat = [i for s in slates for i in s]
    if not flat:
        return 0.0
    return float(np.mean([int(i) in head for i in flat]))


def coverage(slates: Sequence[Sequence[int]], catalog: Iterable[int]) -> float:
    cat = set(map(int, catalog))
    if not cat:
        return 0.0
    seen = {int(i) for s in slates for i in s}
    return len(seen & cat) / len(cat)


def exposure_vs_popularity(exposure: pd.Series, popularity: pd.Series) -> float:
    """Spearman rank correlation of exposure counts with popularity counts.
    Near 1.0 means the system is a popularity mirror -- the bias finding, not a
    bug in the metric."""
    idx = exposure.index.union(popularity.index)
    a = exposure.reindex(idx, fill_value=0).to_numpy(np.float64)
    b = popularity.reindex(idx, fill_value=0).to_numpy(np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b).statistic)


def exposure_counts(log: pd.DataFrame) -> pd.Series:
    return log.groupby("item_id").size()


def cohort_ctr(log: pd.DataFrame, cohort: pd.Series) -> pd.DataFrame:
    """Per-cohort CTR / impressions / mean propensity. `cohort` aligns with
    log.index (e.g. item age bucket, user activity decile)."""
    df = log.assign(cohort=cohort.to_numpy())
    g = df.groupby("cohort", observed=True)
    out = g.agg(impressions=("clicked", "size"), clicks=("clicked", "sum"),
                ctr=("clicked", "mean"), mean_propensity=("propensity", "mean"))
    return out.reset_index()


def floor_breaches(exposure: pd.Series, min_exposure: int) -> pd.Series:
    """Items in the served catalog whose exposure fell under the fairness floor
    (evaluation-plan sec. 7 minimum-exposure floors)."""
    return exposure[exposure < min_exposure]


def audit_report(log: pd.DataFrame, embeddings: dict[int, np.ndarray],
                 head: set[int], catalog: Iterable[int],
                 popularity: pd.Series | None = None) -> dict[str, float | None]:
    """One-call summary consumed by the week-4 report template. `ild_at_k` is null
    when no embedding space was supplied - the metric is undefined there, not 0."""
    slates = slates_from_log(log, slate_size=0)  # slate size inferred from log
    expo = exposure_counts(log)
    rep = {
        "gini_exposure": gini(expo.to_numpy()),
        "ild_at_k": intra_list_diversity(slates, embeddings),
        "popularity_mass": popularity_mass(slates, head),
        "coverage": coverage(slates, catalog),
        "items_below_floor": float(len(floor_breaches(expo, min_exposure=5))),
    }
    if popularity is not None:
        rep["spearman_exposure_popularity"] = exposure_vs_popularity(expo, popularity)
    return rep
