"""`ild_at_k: 0.0` must not mean "the arm is maximally redundant".

`run_ab.py` called `audit_report(..., embeddings={})`, and `intra_list_diversity`
returned 0.0 for "no slate had two embeddable items" - the same value it returns for
a genuinely all-duplicate slate list. The README gates on "intra-list diversity at
k=10 (target: >= 0.6 mean pairwise embedding distance)", so the shipped report read
as a total diversity failure that was never measured. `test_bias.py` compares 0.0 and
positive values inside one process that *does* pass embeddings, so it could not see
the unmeasured case.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recsys.bias import audit_report, intra_list_diversity
from recsys.candidates import ALSCandidateGenerator

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def embeddings() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(3)
    return {i: rng.normal(size=8) for i in range(10)}


def _log(request_ids: list[int], item_ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({
        "request_id": request_ids,
        "item_id": item_ids,
        "position": list(range(len(item_ids))),
        "clicked": [1] * len(item_ids),
        "propensity": [0.9] * len(item_ids),
    })


def test_no_embedding_space_is_not_a_measurement(embeddings):
    slates = [[1, 2, 3], [4, 5, 6]]
    assert intra_list_diversity(slates, embeddings) > 0.5
    assert intra_list_diversity(slates, {}) is None


def test_all_duplicate_items_is_a_real_zero(embeddings):
    assert intra_list_diversity([[3, 3, 3], [7, 7, 7]], embeddings) == pytest.approx(0.0)


def test_slates_too_short_to_pair_are_unmeasured(embeddings):
    assert intra_list_diversity([[1], [2], []], embeddings) is None


def test_audit_report_keeps_the_other_metrics_numeric(embeddings):
    log = _log([1, 1, 1, 2, 2, 2], [1, 2, 3, 4, 5, 6])
    rep = audit_report(log, embeddings={}, head={1}, catalog=range(10))
    assert rep["ild_at_k"] is None
    assert isinstance(rep["gini_exposure"], float)
    assert isinstance(rep["coverage"], float)
    assert audit_report(log, embeddings=embeddings, head={1}, catalog=range(10))["ild_at_k"] > 0.5


def test_als_exposes_the_item_vectors_the_diversity_metric_needs(interactions):
    gen = ALSCandidateGenerator(dim=8, iters=3, seed=1).fit(interactions)
    vectors = gen.item_vectors()
    assert vectors
    assert all(v.shape == (8,) for v in vectors.values())
    slate = list(vectors)[:4]
    assert intra_list_diversity([slate], vectors) is not None


def test_demo_report_contains_a_measured_diversity(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    monkeypatch.chdir(tmp_path)
    sys.argv = ["run_ab.py", "--demo", "--n-requests", "60", "--seed", "5"]
    spec = importlib.util.spec_from_file_location("run_ab", REPO / "scripts" / "run_ab.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    report = json.loads((tmp_path / "reports" / "ab_5.json").read_text(encoding="utf-8"))
    ild = report["bias_audit"]["ild_at_k"]
    assert ild is not None, "the demo still hands audit_report an empty embedding space"
    assert ild > 0.0
