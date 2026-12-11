"""Serving package. App factory in app.py; keep import side effects out."""

from recsys.api.app import PopularityPolicy, create_app

__all__ = ["PopularityPolicy", "create_app"]
