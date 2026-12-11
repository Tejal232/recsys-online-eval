"""API behaviors: health, propensity-bearing recommendations, validation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from recsys.api.app import create_app
from recsys.config import get_settings


def test_health_reports_serving_policy():
    client = TestClient(create_app(get_settings()))
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and "policy" in r.json()


def test_recommend_returns_k_slots_with_propensities():
    client = TestClient(create_app(get_settings()))
    r = client.get("/recommend", params={"user_id": 1, "k": 10})
    assert r.status_code == 200
    body = r.json()
    slots = body["slots"]
    assert len(slots) == 10
    assert all(s["propensity"] > 0 for s in slots)  # required for IPS validity
    assert len({s["item_id"] for s in slots}) == 10  # a slate must not repeat items


def test_recommend_rejects_negative_user():
    client = TestClient(create_app(get_settings()))
    r = client.get("/recommend", params={"user_id": -1, "k": 5})
    assert r.status_code == 422


def test_metrics_counts_requests():
    client = TestClient(create_app(get_settings()))
    client.get("/recommend", params={"user_id": 2, "k": 3})
    m = client.get("/metrics").json()
    assert m.get("requests", 0) >= 1 and m.get("slots", 0) >= 3
