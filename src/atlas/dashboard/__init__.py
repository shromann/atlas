"""Atlas Strategy Intelligence Dashboard.

Provides a FastAPI backend and React frontend for exploring, monitoring,
comparing, and evaluating every trading strategy discovered by Atlas.

The dashboard connects to the existing Atlas research database and strategy
engine. It displays actual persisted research and backtesting results, not
hardcoded or fabricated examples.

The dashboard is a research and analytics interface. It does not execute live
trades or submit orders.
"""

from __future__ import annotations

from atlas.dashboard.api import create_app

__all__ = ["create_app"]
