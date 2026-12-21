"""Dataset loaders and split utilities. See docs/architecture.md section 1."""

from recsys.data.movielens import load_movies, load_ratings
from recsys.data.splits import cold_item_mask, temporal_leave_last_out

__all__ = [
    "load_movies",
    "load_ratings",
    "temporal_leave_last_out",
    "cold_item_mask",
]
