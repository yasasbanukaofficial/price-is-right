"""Shared pytest fixtures for unit, schema, and EDA output tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture()
def sample_raw_datapoint() -> dict[str, Any]:
    """Return a valid raw Amazon Electronics metadata record with rich text."""
    return {
        "title": "Anker Wireless Ergonomic Mouse",
        "price": "29.99",
        "average_rating": 4.6,
        "description": [
            "Designed for all-day comfort, this wireless ergonomic mouse keeps your hand "
            "in a natural resting posture during long coding and editing sessions. "
            "Precision optical tracking works smoothly on wood, glass, and fabric desks. "
            "Engineered for broad compatibility across Windows, macOS, and Linux workstations "
            "without requiring proprietary drivers or background utility software."
        ],
        "features": [
            "2.4GHz wireless connectivity with USB receiver and stable range up to 10 meters.",
            "Adjustable DPI levels (800 / 1200 / 1600) for accurate cursor control.",
            "Quiet left and right buttons with responsive tactile feedback for shared offices.",
            "Auto-sleep power management extends battery life across months of daily usage.",
        ],
        "details": {
            "Item Weight": "8 ounces",
            "Brand": "Anker",
            "Color": "Matte Black",
            "Connectivity Technology": "USB, Wireless",
            "ASIN": "B000TEST01",
            "Model Number": "AK-98ANWVM-UBA",
            "Date First Available": "January 1, 2023",
            "Best Sellers Rank": {"Electronics": 42},
        },
    }


@pytest.fixture(scope="session")
def summary_data(repo_root: Path) -> dict[str, Any]:
    """Load the generated EDA summary artifact from ``reports/summary.json``."""
    summary_path = repo_root / "reports" / "summary.json"
    with summary_path.open(encoding="utf-8") as handle:
        return json.load(handle)
