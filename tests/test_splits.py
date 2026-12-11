"""Split integrity: time order, no future leakage, cold masks from train only."""

from __future__ import annotations

import numpy as np

from recsys.data.splits import cold_item_mask, temporal_leave_last_out


def test_leave_last_out_test_row_is_each_users_latest(interactions):
    parts = temporal_leave_last_out(interactions, n_test=1, n_val=1)
    last = interactions.groupby("user_id")["timestamp"].max()
    for _, row in parts["test"].iterrows():
        assert row.timestamp == last[row.user_id]


def test_no_future_leakage_train_before_val_before_test(interactions):
    parts = temporal_leave_last_out(interactions)
    tr = parts["train"].groupby("user_id")["timestamp"].max()
    va = parts["val"].groupby("user_id")["timestamp"].min()
    te = parts["test"].groupby("user_id")["timestamp"].min()
    common = tr.index.intersection(va.index).intersection(te.index)
    assert (tr[common].to_numpy() < va[common].to_numpy()).all()
    assert (va[common].to_numpy() < te[common].to_numpy()).all()


def test_cold_item_mask_only_uses_train_timestamps(interactions):
    parts = temporal_leave_last_out(interactions)
    items = np.arange(interactions["item_id"].max() + 1)
    ref = parts["train"]["timestamp"].max()
    mask = cold_item_mask(parts["train"], items, reference_time=ref, age_days=1.0)
    assert mask.dtype == bool and mask.any()  # late-appearing items are cold
