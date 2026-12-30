"""Lightweight parsing and text-scrubbing utilities for Amazon metadata."""

import json
import re
from typing import Any, Mapping, Optional

from price_prediction.schema import Item

MIN_PRICE = 0.0
MAX_PRICE = 1000.0
MIN_CHARS = 600
MAX_TEXT_EACH = 3000
MAX_TEXT_TOTAL = 4000

REMOVALS = (
    "Part Number",
    "Best Sellers Rank",
    "Batteries Included",
    "Batteries Required",
    "Item model number",
    "Date First Available",
    "Model Number",
    "ASIN",
)

_NOISE_RE = re.compile(
    r"!?\[[^\]\n]*\]\([^)\n]*\)"
    r"|!?\[[^\]\n]*\]\[[^\]\n]*\]"
    r"|\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+\b"
)
_EMPTY_PAREN_RE = re.compile(
    r"\([ \t]*Model[ \t]*(?:/[ \t]*)*\)|\([ \t]*\)|(?:/[ \t]*){2,}",
    flags=re.I,
)
_WS_RE = re.compile(r"[ \t]+")

# Conversion factors to pounds for consistent weight comparisons.
_WEIGHT_TO_LB = {
    "pound": 1.0, "pounds": 1.0, "lb": 1.0, "lbs": 1.0,
    "ounce": 1 / 16, "ounces": 1 / 16, "oz": 1 / 16,
    "kilogram": 2.20462, "kilograms": 2.20462, "kg": 2.20462,
    "gram": 1 / 453.592, "grams": 1 / 453.592, "g": 1 / 453.592,
}


def simplify(value: Any, limit: int = MAX_TEXT_EACH) -> str:
    """Flatten a list or string into single-spaced text truncated to ``limit``."""
    text = " ".join(map(str, value)) if isinstance(value, list) else str(value)
    return _WS_RE.sub(
        " ",
        text.replace("\n", " ").replace("\r", "").replace("\t", "").replace("w/", ""),
    ).strip()[:limit]


def get_weight(details: Mapping[str, Any]) -> float:
    """Extract item weight in pounds; returns ``0.0`` when missing or unparseable."""
    raw = details.get("Item Weight")
    if not raw or not isinstance(raw, str):
        return 0.0
    parts = raw.strip().split()
    if len(parts) < 2:
        return 0.0
    try:
        amount = float(parts[0].replace(",", ""))
    except ValueError:
        return 0.0
    factor = _WEIGHT_TO_LB.get(parts[1].lower())
    return amount * factor if factor is not None else 0.0


def scrub(
    title: str,
    description: Any,
    features: Any,
    average_rating: Any,
    details: Mapping[str, Any],
    max_total: int = MAX_TEXT_TOTAL,
) -> str:
    """Build a cleaned text representation without mutating ``details``."""
    cleaned_details = {k: v for k, v in details.items() if k not in REMOVALS}
    sections = [title]
    if description:
        sections.append(simplify(description))
    if features:
        sections.append(simplify(features))
    if average_rating:
        sections.append(f"Average rating: {average_rating}")
    if cleaned_details:
        sections.append(json.dumps(cleaned_details))

    text = "\n".join(sections)
    text = _NOISE_RE.sub(" ", text)
    text = _EMPTY_PAREN_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()[:max_total]


def parse(
    datapoint: Mapping[str, Any],
    category: str = "Electronics",
    min_price: float = MIN_PRICE,
    max_price: float = MAX_PRICE,
    min_chars: int = MIN_CHARS,
) -> Optional[Item]:
    """Parse a raw dataset record into an ``Item`` if price and text pass bounds."""
    try:
        price = float(datapoint["price"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (min_price <= price <= max_price):
        return None

    raw_details = datapoint.get("details")
    try:
        details = json.loads(raw_details) if isinstance(raw_details, str) else (raw_details or {})
    except (TypeError, json.JSONDecodeError):
        details = {}

    title = str(datapoint.get("title") or "").strip()
    full = scrub(
        title=title,
        description=datapoint.get("description"),
        features=datapoint.get("features"),
        average_rating=datapoint.get("average_rating"),
        details=details,
    )
    if len(full) < min_chars:
        return None

    return Item(
        title=title,
        price=price,
        category=category,
        full=full,
        weight=get_weight(details),
    )
