from pydantic import BaseModel, ConfigDict, Field

from app.schemas.dish import DishCompatibility


class RestaurantResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    city: str
    cuisine: str
    description: str | None = None
    lat: float | None = None
    lng: float | None = None
    rating: float | None = None
    open_hours: str | None = None
    is_open: bool
    price_band: int | None = None


class DishResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool | None = None
    spice_level: int | None = None
    allergens: str | None = ""
    price: int = Field(ge=0)
    prep_minutes: int | None = None
    rating: float | None = None
    compatibility: DishCompatibility | None = None


class RestaurantMenuResponse(BaseModel):
    restaurant_id: str
    restaurant_name: str
    total_dishes: int = Field(ge=0)
    menu: list[DishResponse] = Field(default_factory=list)


__all__ = [
    "RestaurantResponse",
    "DishResponse",
    "RestaurantMenuResponse",
]
