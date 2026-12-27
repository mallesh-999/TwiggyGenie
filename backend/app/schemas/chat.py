"""Pydantic v2 request and response schemas for the authenticated chat API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


CheckoutConfirmAction = Literal["confirm_first", "confirm_high_value", "decline"]
CancelConfirmAction = Literal["confirm", "decline"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def check_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be empty or whitespace-only")
        return cleaned


class CheckoutConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: CheckoutConfirmAction


class CancelConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: CancelConfirmAction


class PendingCheckoutInfo(BaseModel):
    expected_total: int = Field(ge=0)
    requires_high_value_reconfirm: bool = False
    first_confirmed: bool = False
    high_value_confirmed: bool = False
    expires_at: str


class PendingCancelInfo(BaseModel):
    order_id: int = Field(gt=0)
    order_status: str


class ChatResponse(BaseModel):
    reply: str
    pending_checkout: PendingCheckoutInfo | None = None
    pending_cancel: PendingCancelInfo | None = None
    cart: dict[str, Any] | None = None
    provider_error: bool = False


class ConfirmResponse(BaseModel):
    status: str
    message: str
    order: dict[str, Any] | None = None
    pending_checkout: PendingCheckoutInfo | None = None
    pending_cancel: PendingCancelInfo | None = None
    cart: dict[str, Any] | None = None


__all__ = [
    "CancelConfirmAction",
    "CancelConfirmRequest",
    "ChatRequest",
    "ChatResponse",
    "CheckoutConfirmAction",
    "CheckoutConfirmRequest",
    "ConfirmResponse",
    "PendingCancelInfo",
    "PendingCheckoutInfo",
]
