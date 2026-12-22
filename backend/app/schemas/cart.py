from pydantic import BaseModel, Field


class CartItemResponse(BaseModel):
    dish_id: str
    dish_name: str
    quantity: int = Field(gt=0)
    unit_price: int = Field(ge=0)
    subtotal: int = Field(ge=0)


class CartResponse(BaseModel):
    user_id: int
    restaurant_id: str | None = None
    items: list[CartItemResponse] = Field(default_factory=list)
    total_items: int = Field(ge=0)
    total_price: int = Field(ge=0)


class CartAddResponse(BaseModel):
    message: str
    dish: str
    quantity: int = Field(gt=0)


class CartUpdateResponse(BaseModel):
    message: str
    dish_id: str
    quantity: int = Field(gt=0)


class CartRemoveResponse(BaseModel):
    message: str
    dish_id: str


__all__ = [
    "CartItemResponse",
    "CartResponse",
    "CartAddResponse",
    "CartUpdateResponse",
    "CartRemoveResponse",
]
