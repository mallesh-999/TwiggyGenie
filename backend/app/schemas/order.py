from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.order import OrderStatus


class OrderStatusUpdate(BaseModel):
    status: OrderStatus


class OrderItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int
    dish_id: str
    dish_name: str
    unit_price: int = Field(ge=0)
    quantity: int = Field(gt=0)
    subtotal: int = Field(ge=0)


class OrderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    restaurant_id: str
    total_price: int = Field(ge=0)
    status: OrderStatus
    created_at: datetime


class OrderDetailResponse(OrderResponse):
    items: list[OrderItemResponse] = Field(default_factory=list)


__all__ = [
    "OrderStatus",
    "OrderStatusUpdate",
    "OrderItemResponse",
    "OrderResponse",
    "OrderDetailResponse",
]
