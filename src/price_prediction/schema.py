"""Item Pydantic model with built-in ``Item.parse()`` matching the repo's main-branch design."""

import json
from typing import Any, Mapping, Optional

from pydantic import BaseModel

from price_prediction.parser import MAX_PRICE, MIN_CHARS, MIN_PRICE, get_weight, scrub


class Item(BaseModel):
    """Normalized product record used across EDA, ML, and LLM pipelines."""

    title: str
    price: float
    category: str
    full: Optional[str] = None
    weight: Optional[float] = None
    summary: Optional[str] = None
    prompt: Optional[str] = None
    id: Optional[int] = None

    def __repr__(self) -> str:
        return f"<{self.title} = ${self.price:.2f}>"

    @classmethod
    def parse(
        cls,
        datapoint: Mapping[str, Any],
        category: str = "Electronics",
        min_price: float = MIN_PRICE,
        max_price: float = MAX_PRICE,
        min_chars: int = MIN_CHARS,
    ) -> Optional["Item"]:
        """Parse a raw dataset record into an ``Item`` if price and text pass bounds."""
        try:
            price = float(datapoint["price"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (min_price <= price <= max_price):
            return None

        raw_details = datapoint.get("details")
        try:
            details = json.loads(raw_details) if isinstance(raw_details, str) else raw_details
        except (TypeError, json.JSONDecodeError):
            details = {}
        if not isinstance(details, Mapping):
            details = {}

        title = str(datapoint.get("title") or "").strip()
        full = scrub(title, datapoint.get("description"), datapoint.get("features"), datapoint.get("average_rating"), details)
        if len(full) < min_chars:
            return None

        return cls(title=title, price=price, category=category, full=full, weight=get_weight(details))
