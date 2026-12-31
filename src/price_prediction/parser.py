"""Text-cleaning and weight-parsing helpers customized from ed-donner/llm_engineering week6/pricer/parser.py."""

import json
import re
from typing import Any, Mapping

MIN_PRICE = 0.0
MAX_PRICE = 5000.0
MIN_CHARS = 600
MAX_TEXT_EACH = 3000
MAX_TEXT_TOTAL = 4000

# Metadata keys that add noise or leak listing identifiers without pricing signal.
REMOVALS = frozenset((
    "Part Number",
    "Best Sellers Rank",
    "Batteries Included?",
    "Batteries Required?",
    "Batteries Included",
    "Batteries Required",
    "Item model number",
    "Date First Available",
    "Model Number",
    "ASIN",
))

# Conversion factors to pounds so weights across units are directly comparable.
# Note: fixed from ed-donner reference where kg divided by 0.453592 instead of multiplying by 2.20462.
_WEIGHT_TO_LB = {
    "pound": 1.0, "pounds": 1.0, "lb": 1.0, "lbs": 1.0,
    "ounce": 1 / 16, "ounces": 1 / 16, "oz": 1 / 16,
    "kilogram": 2.20462, "kilograms": 2.20462, "kg": 2.20462,
    "gram": 1 / 453.592, "grams": 1 / 453.592, "g": 1 / 453.592,
    "milligram": 1 / 453592, "milligrams": 1 / 453592, "mg": 1 / 453592,
}

# Only strip 7+ char uppercase SKU/part codes (ed-donner pattern) so specs like 4K, 5G, 1080p, i7 stay intact.
_SKU_RE = re.compile(r"\b(?=[A-Z0-9]{7,}\b)(?=.*[A-Z])(?=.*\d)[A-Z0-9]+\b", re.ASCII)
_MD_RE = re.compile(r"!?\[[^\]\n]*\]\([^)\n]*\)|!?\[[^\]\n]*\]\[[^\]\n]*\]")
_EMPTY_PAREN_RE = re.compile(r"\(\s*Model\s*(?:/\s*)*\)|\(\s*\)|(?:/\s*){2,}", flags=re.I)


def simplify(value: Any, limit: int = MAX_TEXT_EACH) -> str:
    """Flatten a list or string into single-spaced text truncated to ``limit``."""
    text = " ".join(map(str, value)) if isinstance(value, list) else str(value)
    # str.split()/join runs in C and is ~11x faster than regex whitespace replacement.
    return " ".join(text.replace("w/", "").split())[:limit]


def get_weight(details: Mapping[str, Any]) -> float:
    """Extract item weight in pounds; returns ``0.0`` when missing or unparseable."""
    raw = details.get("Item Weight")
    parts = raw.strip().split() if isinstance(raw, str) else []
    if len(parts) < 2:
        return 0.0
    try:
        amount = float(parts[0].replace(",", ""))
    except ValueError:
        return 0.0
    unit = parts[1].lower()
    if unit == "hundredths" and len(parts) >= 3 and parts[2].lower() == "pounds":
        return amount / 100
    return amount * _WEIGHT_TO_LB.get(unit, 0.0)


def scrub(
    title: str,
    description: Any,
    features: Any,
    average_rating: Any,
    details: Mapping[str, Any],
    max_total: int = MAX_TEXT_TOTAL,
) -> str:
    """Clean and combine product fields without mutating the caller's ``details`` dict."""
    cleaned = {k: v for k, v in details.items() if k not in REMOVALS}
    parts = [title]
    if description:
        parts.append(simplify(description))
    if features:
        parts.append(simplify(features))
    if average_rating:
        parts.append(f"Average rating: {average_rating}")
    if cleaned:
        parts.append(json.dumps(cleaned))

    text = "\n".join(parts)
    if "[" in text:
        text = _MD_RE.sub(" ", text)
    text = _SKU_RE.sub(" ", text)
    if "(" in text or text.count("/") >= 2:
        text = _EMPTY_PAREN_RE.sub(" ", text)
    return "\n".join(" ".join(ln.split()) for ln in text.split("\n")).strip()[:max_total]
