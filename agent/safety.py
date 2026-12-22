"""Safety policy and stateful confirmation primitives for agent tool execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import hmac
import json
from typing import Any

from pydantic import BaseModel, Field


class SafetyLevel(str, Enum):
    SAFE = "safe"
    CONFIRMATION_REQUIRED = "confirmation_required"
    BLOCKED = "blocked"


class SafetyDecision(BaseModel):
    level: SafetyLevel
    reason: str
    requires_high_value_reconfirm: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


TOOL_SAFETY_LEVELS: dict[str, SafetyLevel] = {
    "get_user_profile": SafetyLevel.SAFE,
    "search_restaurants": SafetyLevel.SAFE,
    "get_restaurant_menu": SafetyLevel.SAFE,
    "search_dishes": SafetyLevel.SAFE,
    "add_to_cart": SafetyLevel.SAFE,
    "view_cart": SafetyLevel.SAFE,
    "update_cart_item": SafetyLevel.SAFE,
    "remove_cart_item": SafetyLevel.SAFE,
    "list_orders": SafetyLevel.SAFE,
    "get_order_details": SafetyLevel.SAFE,
    "place_order": SafetyLevel.CONFIRMATION_REQUIRED,
    "cancel_order": SafetyLevel.CONFIRMATION_REQUIRED,
}


def extract_valid_total(cart: dict[str, Any]) -> int | None:
    """Extract a validated non-negative integer total_price from backend cart data.

    Fails closed (returns None) for missing, boolean, non-integer, or negative values.
    """
    if not isinstance(cart, dict):
        return None
    raw_total = cart.get("total_price")
    if isinstance(raw_total, bool) or not isinstance(raw_total, int):
        return None
    if raw_total < 0:
        return None
    return raw_total


def compute_cart_fingerprint(cart: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint of an authoritative backend cart.

    Fails closed if user_id, restaurant_id, items, or total_price is missing or invalid.
    """
    total_price = extract_valid_total(cart)
    if total_price is None:
        raise ValueError("Cart total_price is missing or invalid")

    user_id = cart.get("user_id")
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError("Cart user_id is missing or invalid")

    restaurant_id = cart.get("restaurant_id")
    if not isinstance(restaurant_id, str) or not restaurant_id.strip():
        raise ValueError("Cart restaurant_id is missing or invalid")
    restaurant_id = restaurant_id.strip()

    raw_items = cart.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("Cart items must be a list")

    canonical_items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            raise ValueError("Invalid cart item entry")
        dish_id = item.get("dish_id")
        quantity = item.get("quantity")
        unit_price = item.get("unit_price")
        item_rest_id = item.get("restaurant_id")
        if (
            not isinstance(dish_id, str)
            or not dish_id
            or isinstance(quantity, bool)
            or not isinstance(quantity, int)
            or quantity <= 0
            or isinstance(unit_price, bool)
            or not isinstance(unit_price, int)
            or unit_price < 0
        ):
            raise ValueError("Cart item contains invalid dish_id, quantity, or unit_price")
        if item_rest_id is not None:
            if not isinstance(item_rest_id, str) or item_rest_id.strip() != restaurant_id:
                raise ValueError("Cart item restaurant_id does not match cart restaurant_id")
        canonical_items.append(
            {
                "dish_id": dish_id,
                "quantity": quantity,
                "unit_price": unit_price,
            }
        )

    canonical_items.sort(key=lambda entry: entry["dish_id"])
    payload = {
        "user_id": user_id,
        "restaurant_id": restaurant_id,
        "items": canonical_items,
        "total_price": total_price,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


DEFAULT_CONFIRMATION_TTL_SECONDS = 300.0


@dataclass
class PendingConfirmation:
    """Application-owned, single-use confirmation state bound to an exact cart snapshot."""

    user_id: int
    cart_fingerprint: str
    expected_total: int
    requires_high_value_reconfirm: bool = False
    first_confirmed: bool = False
    high_value_confirmed: bool = False
    consumed: bool = False
    expires_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
        + timedelta(seconds=DEFAULT_CONFIRMATION_TTL_SECONDS)
    )

    @classmethod
    def from_cart(
        cls,
        cart: dict[str, Any],
        *,
        high_value_threshold: int = 2000,
        ttl_seconds: float = DEFAULT_CONFIRMATION_TTL_SECONDS,
        now: datetime | None = None,
    ) -> PendingConfirmation:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        total = extract_valid_total(cart)
        if total is None:
            raise ValueError("Cart total_price is missing or invalid")
        fingerprint = compute_cart_fingerprint(cart)
        user_id = cart["user_id"]
        base_time = now if now is not None else datetime.now(timezone.utc)
        return cls(
            user_id=user_id,
            cart_fingerprint=fingerprint,
            expected_total=total,
            requires_high_value_reconfirm=total > high_value_threshold,
            expires_at=base_time + timedelta(seconds=ttl_seconds),
        )

    def is_expired(self, *, now: datetime | None = None) -> bool:
        current = now if now is not None else datetime.now(timezone.utc)
        expiry = self.expires_at
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return current >= expiry

    def confirm_first(
        self,
        *,
        user_id: int,
        current_cart: dict[str, Any],
        now: datetime | None = None,
    ) -> None:
        if self.consumed:
            raise ValueError("Confirmation has already been used")
        if self.is_expired(now=now):
            raise ValueError("Confirmation has expired; please confirm again")
        if user_id != self.user_id:
            raise ValueError("Confirmation does not belong to this user")
        if not hmac.compare_digest(compute_cart_fingerprint(current_cart), self.cart_fingerprint):
            raise ValueError("Cart changed after confirmation was created")
        self.first_confirmed = True

    def confirm_high_value(
        self,
        *,
        user_id: int,
        current_cart: dict[str, Any],
        now: datetime | None = None,
    ) -> None:
        if self.consumed:
            raise ValueError("Confirmation has already been used")
        if self.is_expired(now=now):
            raise ValueError("Confirmation has expired; please confirm again")
        if user_id != self.user_id:
            raise ValueError("Confirmation does not belong to this user")
        if not self.first_confirmed:
            raise ValueError("Initial confirmation is required before high-value confirmation")
        if not hmac.compare_digest(compute_cart_fingerprint(current_cart), self.cart_fingerprint):
            raise ValueError("Cart changed after confirmation was created")
        self.high_value_confirmed = True

    def consume(self) -> None:
        self.consumed = True


@dataclass
class PendingCancelConfirmation:
    """Application-owned, single-use confirmation state bound to one order and status."""

    user_id: int
    order_id: int
    order_status: str
    confirmed: bool = False
    consumed: bool = False

    def confirm(self, *, user_id: int, order_id: int, order_status: str) -> None:
        if self.consumed:
            raise ValueError("Cancellation confirmation has already been used")
        if user_id != self.user_id or order_id != self.order_id or order_status != self.order_status:
            raise ValueError("Cancellation confirmation does not match target order")
        self.confirmed = True

    def consume(self) -> None:
        self.consumed = True


def evaluate_tool_safety(
    tool_name: str,
    *,
    order_total: Any = None,
    high_value_threshold: int = 2000,
    user_confirmed: bool = False,
    high_value_confirmed: bool = False,
) -> SafetyDecision:
    """Classify whether a tool call may proceed, needs confirmation, or is blocked.

    Fails closed when place_order receives a missing, invalid, boolean, or negative total.
    """
    base_level = TOOL_SAFETY_LEVELS.get(tool_name)
    if base_level is None:
        return SafetyDecision(
            level=SafetyLevel.BLOCKED,
            reason=f"Tool '{tool_name}' is not permitted",
        )

    if base_level == SafetyLevel.SAFE:
        return SafetyDecision(
            level=SafetyLevel.SAFE,
            reason="Read-only or reversible operation",
        )

    if tool_name == "place_order":
        if isinstance(order_total, bool) or not isinstance(order_total, int) or order_total < 0:
            return SafetyDecision(
                level=SafetyLevel.BLOCKED,
                reason="Unable to verify a valid cart total before checkout",
            )
        if not user_confirmed:
            return SafetyDecision(
                level=SafetyLevel.CONFIRMATION_REQUIRED,
                reason="Explicit user confirmation is required before placing an order",
                metadata={"order_total": order_total},
            )
        if order_total > high_value_threshold and not high_value_confirmed:
            return SafetyDecision(
                level=SafetyLevel.CONFIRMATION_REQUIRED,
                reason=(
                    f"Order total exceeds {high_value_threshold}; "
                    "a second explicit confirmation is required"
                ),
                requires_high_value_reconfirm=True,
                metadata={"order_total": order_total, "threshold": high_value_threshold},
            )
        return SafetyDecision(
            level=SafetyLevel.SAFE,
            reason="Order placement explicitly confirmed by user",
        )

    if tool_name == "cancel_order":
        if not user_confirmed:
            return SafetyDecision(
                level=SafetyLevel.CONFIRMATION_REQUIRED,
                reason="Explicit user confirmation is required before cancelling an order",
            )
        return SafetyDecision(
            level=SafetyLevel.SAFE,
            reason="Order cancellation explicitly confirmed by user",
        )

    return SafetyDecision(
        level=SafetyLevel.BLOCKED,
        reason=f"Unhandled safety policy for tool '{tool_name}'",
    )


def wrap_untrusted_text(text: str | None, *, source: str) -> dict[str, Any]:
    """Tag untrusted database text so downstream components treat it strictly as data."""
    return {
        "untrusted_data": True,
        "source": source,
        "content": text or "",
    }
