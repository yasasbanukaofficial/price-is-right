"""Pydantic schema for parsed Amazon product records."""

from typing import Optional

from pydantic import BaseModel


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
