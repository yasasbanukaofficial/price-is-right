from typing import Optional
from pydantic import BaseModel

class Item(BaseModel):
    """
    An item in the dataset which is a datapoint in the training data.
    """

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

