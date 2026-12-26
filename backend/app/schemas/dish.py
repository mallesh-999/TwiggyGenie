from typing import Literal

from pydantic import BaseModel, Field


DietType = Literal["veg", "jain", "eggetarian", "nonveg"]
AllergenMetadataStatus = Literal["known", "missing", "unknown"]
CompatibilityReason = Literal[
    "diet_incompatible",
    "diet_metadata_unknown",
    "allergen_conflict",
    "allergen_metadata_missing",
    "allergen_metadata_unknown",
]


class DishCompatibility(BaseModel):
    is_compatible: bool
    diet_compatible: bool
    allergen_compatible: bool
    allergen_metadata_status: AllergenMetadataStatus
    conflicting_allergens: list[str] = Field(default_factory=list)
    reasons: list[CompatibilityReason] = Field(default_factory=list)


class DishSearchItem(BaseModel):
    dish_id: str
    dish_name: str
    restaurant_id: str
    restaurant_name: str
    city: str
    cuisine: str
    is_open: bool
    veg_type: str
    jain_friendly: bool
    spice_level: int | None = None
    allergens: list[str] = Field(default_factory=list)
    price: int = Field(ge=0)
    prep_minutes: int | None = None
    rating: float | None = None


class DishSearchResponse(BaseModel):
    applied_diet: DietType
    excluded_allergens: list[str] = Field(default_factory=list)
    total_results: int = Field(ge=0)
    dishes: list[DishSearchItem] = Field(default_factory=list)


__all__ = [
    "AllergenMetadataStatus",
    "CompatibilityReason",
    "DietType",
    "DishCompatibility",
    "DishSearchItem",
    "DishSearchResponse",
]
