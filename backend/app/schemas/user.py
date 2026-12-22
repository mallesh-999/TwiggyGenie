
from pydantic import BaseModel, Field
from typing import Literal


class UserProfile(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]

    allergens: list[str] = Field(default_factory=list)

    city: str

    budget: int = Field(default=500, gt=0)
