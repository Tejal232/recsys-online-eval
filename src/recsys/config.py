"""Central configuration via pydantic-settings. Env prefix: RECSYS_ (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECSYS_", env_file=".env", extra="ignore")

    # paths
    data_dir: Path = Path("./data/raw")
    artifacts_dir: Path = Path("./artifacts")
    reports_dir: Path = Path("./reports")
    seed: int = 42

    # offline evaluation
    top_k: int = 10
    candidate_pool: int = 200
    positive_rating: float = 4.0

    # implicit feedback
    als_alpha: float = 40.0
    als_dim: int = 64
    als_reg: float = 0.1
    als_iters: int = 15
    session_gap_min: int = 30

    # torch models (two-tower, item2vec SGNS)
    embed_dim: int = 128
    batch_size: int = 1024
    softmax_temp: float = 0.05
    train_epochs: int = 3

    # simulator
    sim_impressions: int = 1_000_000
    slate_size: int = 10
    epsilon: float = 0.10
    baseline_ctr: float = 0.05

    # counterfactual estimators
    propensity_clip: float = 0.01
    bootstrap_rounds: int = 1000

    # serving
    api_host: str = "0.0.0.0"
    api_port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
