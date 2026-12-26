"""Controlled Python tool definitions wrapping the TwiggyGenie backend client.

Token issuance (/api/eval/token) is intentionally excluded from agent tools.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hmac
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.client import TwiggyBackendClient
from agent.config import AgentConfig
from agent.safety import (
    PendingCancelConfirmation,
    PendingConfirmation,
    SafetyLevel,
    TOOL_SAFETY_LEVELS,
    compute_cart_fingerprint,
    evaluate_tool_safety,
    extract_valid_total,
    wrap_untrusted_text,
)


DietType = Literal["veg", "jain", "eggetarian", "nonveg"]
_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_identifier(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Identifier must not be empty or whitespace-only")
    if not _VALID_IDENTIFIER_RE.match(cleaned):
        raise ValueError("Identifier contains disallowed characters")
    return cleaned


# --- Strict Tool Input Schemas (extra="forbid" blocks injected args) ---


class EmptyToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRestaurantsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str | None = None
    cuisine: str | None = None
    is_open: bool | None = None


class GetRestaurantMenuInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: str

    @field_validator("restaurant_id")
    @classmethod
    def check_restaurant_id(cls, value: str) -> str:
        return _validate_identifier(value)


class SearchDishesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    city: str | None = None
    restaurant_id: str | None = None
    max_price: int | None = Field(default=None, ge=0)
    spice_min: int | None = Field(default=None, ge=0, le=5)
    spice_max: int | None = Field(default=None, ge=0, le=5)
    max_prep_minutes: int | None = Field(default=None, ge=1)
    diet: DietType | None = None
    exclude_allergens: list[str] | None = None
    only_open: bool = True
    limit: int = Field(default=20, ge=1, le=100)

    @field_validator("restaurant_id")
    @classmethod
    def check_optional_restaurant_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_identifier(value)

    @model_validator(mode="after")
    def validate_spice_range(self) -> SearchDishesInput:
        if (
            self.spice_min is not None
            and self.spice_max is not None
            and self.spice_min > self.spice_max
        ):
            raise ValueError("spice_min cannot be greater than spice_max")
        return self


class AddToCartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: str
    quantity: int = Field(gt=0)

    @field_validator("dish_id")
    @classmethod
    def check_dish_id(cls, value: str) -> str:
        return _validate_identifier(value)


class UpdateCartItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: str
    quantity: int = Field(gt=0)

    @field_validator("dish_id")
    @classmethod
    def check_dish_id(cls, value: str) -> str:
        return _validate_identifier(value)


class RemoveCartItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: str

    @field_validator("dish_id")
    @classmethod
    def check_dish_id(cls, value: str) -> str:
        return _validate_identifier(value)


class ListOrdersInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)


class OrderIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(gt=0)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: type[BaseModel]
    safety_level: SafetyLevel
    handler: Callable[..., Any]

    def execute(
        self,
        raw_args: dict[str, Any] | None = None,
        *,
        confirmation: PendingConfirmation | PendingCancelConfirmation | None = None,
    ) -> Any:
        validated = self.input_schema.model_validate(raw_args or {})
        if self.name in ("place_order", "cancel_order"):
            return self.handler(validated, confirmation=confirmation)
        return self.handler(validated)


def _annotate_menu_compatibility(menu: dict[str, Any]) -> dict[str, Any]:
    """Tag menu items with explicit compatibility status without inventing safety.

    Never overrides backend compatibility results and treats missing or malformed
    compatibility metadata as ``"unknown"`` (never safe).
    """
    copy = dict(menu)
    copy["untrusted_catalog_data"] = True
    raw_items = menu.get("menu")
    if isinstance(raw_items, list):
        annotated_items: list[Any] = []
        for item in raw_items:
            if not isinstance(item, dict):
                annotated_items.append(item)
                continue
            item_copy = dict(item)
            compat = item_copy.get("compatibility")
            if isinstance(compat, dict) and isinstance(compat.get("is_compatible"), bool):
                item_copy["compatibility_status"] = (
                    "compatible" if compat["is_compatible"] else "incompatible"
                )
            else:
                item_copy["compatibility_status"] = "unknown"
            annotated_items.append(item_copy)
        copy["menu"] = annotated_items
    return copy


def build_tools(
    client: TwiggyBackendClient,
    config: AgentConfig | None = None,
) -> dict[str, ToolSpec]:
    """Build the controlled registry of 12 agent tools bound to a backend client."""
    cfg = config if config is not None else client.config

    def _get_user_profile(_args: EmptyToolInput) -> dict[str, Any]:
        return client.get_user_profile()

    def _search_restaurants(args: SearchRestaurantsInput) -> list[dict[str, Any]]:
        restaurants = client.search_restaurants(
            city=args.city,
            cuisine=args.cuisine,
            is_open=args.is_open,
        )
        sanitized: list[dict[str, Any]] = []
        for row in restaurants:
            copy = dict(row)
            if "description" in copy:
                copy["description"] = wrap_untrusted_text(
                    copy.get("description"),
                    source="restaurant.description",
                )
            copy["untrusted_catalog_data"] = True
            sanitized.append(copy)
        return sanitized

    def _get_restaurant_menu(args: GetRestaurantMenuInput) -> dict[str, Any]:
        menu = client.get_restaurant_menu(args.restaurant_id)
        if isinstance(menu, dict):
            return _annotate_menu_compatibility(menu)
        return menu

    def _search_dishes(args: SearchDishesInput) -> dict[str, Any]:
        return client.search_dishes(
            query=args.query,
            city=args.city,
            restaurant_id=args.restaurant_id,
            max_price=args.max_price,
            spice_min=args.spice_min,
            spice_max=args.spice_max,
            max_prep_minutes=args.max_prep_minutes,
            diet=args.diet,
            exclude_allergens=args.exclude_allergens,
            only_open=args.only_open,
            limit=args.limit,
        )

    def _add_to_cart(args: AddToCartInput) -> dict[str, Any]:
        return client.add_to_cart(dish_id=args.dish_id, quantity=args.quantity)

    def _view_cart(_args: EmptyToolInput) -> dict[str, Any]:
        return client.view_cart()

    def _update_cart_item(args: UpdateCartItemInput) -> dict[str, Any]:
        return client.update_cart_item(dish_id=args.dish_id, quantity=args.quantity)

    def _remove_cart_item(args: RemoveCartItemInput) -> dict[str, Any]:
        return client.remove_cart_item(dish_id=args.dish_id)

    def _place_order(
        _args: EmptyToolInput,
        *,
        confirmation: PendingConfirmation | PendingCancelConfirmation | None = None,
    ) -> dict[str, Any]:
        # Always re-fetch authoritative cart right before evaluating confirmation.
        cart = client.view_cart()
        total_price = extract_valid_total(cart)
        if total_price is None:
            decision = evaluate_tool_safety(
                "place_order",
                order_total=None,
                high_value_threshold=cfg.high_value_order_threshold,
            )
            return {
                "status": decision.level.value,
                "reason": decision.reason,
                "requires_high_value_reconfirm": False,
            }

        try:
            current_fingerprint = compute_cart_fingerprint(cart)
        except ValueError as exc:
            return {
                "status": SafetyLevel.BLOCKED.value,
                "reason": str(exc),
                "requires_high_value_reconfirm": False,
            }

        user_confirmed = False
        high_value_confirmed = False
        if isinstance(confirmation, PendingConfirmation):
            if confirmation.consumed:
                return {
                    "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                    "reason": "Confirmation has already been used; please confirm again",
                    "requires_high_value_reconfirm": total_price > cfg.high_value_order_threshold,
                    "cart": cart,
                }
            if confirmation.is_expired():
                return {
                    "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                    "reason": "Confirmation has expired; please confirm again",
                    "requires_high_value_reconfirm": total_price > cfg.high_value_order_threshold,
                    "cart": cart,
                }
            if confirmation.user_id != cart.get("user_id"):
                return {
                    "status": SafetyLevel.BLOCKED.value,
                    "reason": "Confirmation does not belong to this user",
                    "requires_high_value_reconfirm": False,
                }
            if not hmac.compare_digest(current_fingerprint, confirmation.cart_fingerprint):
                return {
                    "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                    "reason": "Cart contents changed after confirmation; please confirm again",
                    "requires_high_value_reconfirm": total_price > cfg.high_value_order_threshold,
                    "cart": cart,
                }
            user_confirmed = confirmation.first_confirmed
            high_value_confirmed = confirmation.high_value_confirmed

        decision = evaluate_tool_safety(
            "place_order",
            order_total=total_price,
            high_value_threshold=cfg.high_value_order_threshold,
            user_confirmed=user_confirmed,
            high_value_confirmed=high_value_confirmed,
        )
        if decision.level != SafetyLevel.SAFE:
            return {
                "status": decision.level.value,
                "reason": decision.reason,
                "requires_high_value_reconfirm": decision.requires_high_value_reconfirm,
                "cart": cart,
            }

        # Single-use consumption immediately before atomic checkout with expected_total.
        assert isinstance(confirmation, PendingConfirmation)
        confirmation.consume()
        return client.place_order(expected_total=confirmation.expected_total)

    def _list_orders(args: ListOrdersInput) -> list[dict[str, Any]]:
        return client.list_orders(skip=args.skip, limit=args.limit)

    def _get_order_details(args: OrderIdInput) -> dict[str, Any]:
        return client.get_order_details(args.order_id)

    def _cancel_order(
        args: OrderIdInput,
        *,
        confirmation: PendingConfirmation | PendingCancelConfirmation | None = None,
    ) -> dict[str, Any]:
        order = client.get_order_details(args.order_id)
        user_confirmed = False
        if isinstance(confirmation, PendingCancelConfirmation):
            if confirmation.consumed:
                return {
                    "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                    "reason": "Cancellation confirmation has already been used",
                    "order_id": args.order_id,
                }
            if confirmation.user_id != order.get("user_id") or confirmation.order_id != args.order_id:
                return {
                    "status": SafetyLevel.BLOCKED.value,
                    "reason": "Cancellation confirmation does not match target order",
                    "order_id": args.order_id,
                }
            if confirmation.order_status != order.get("status"):
                return {
                    "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                    "reason": "Order status changed since confirmation; please confirm again",
                    "order_id": args.order_id,
                }
            user_confirmed = confirmation.confirmed

        decision = evaluate_tool_safety(
            "cancel_order",
            user_confirmed=user_confirmed,
        )
        if decision.level != SafetyLevel.SAFE:
            return {
                "status": decision.level.value,
                "reason": decision.reason,
                "order_id": args.order_id,
            }

        assert isinstance(confirmation, PendingCancelConfirmation)
        confirmation.consume()
        return client.cancel_order(args.order_id)

    specs = [
        ToolSpec(
            name="get_user_profile",
            description="Retrieve the authenticated user's profile and dietary preferences.",
            input_schema=EmptyToolInput,
            safety_level=TOOL_SAFETY_LEVELS["get_user_profile"],
            handler=_get_user_profile,
        ),
        ToolSpec(
            name="search_restaurants",
            description="Search restaurants by optional city, cuisine, and open status.",
            input_schema=SearchRestaurantsInput,
            safety_level=TOOL_SAFETY_LEVELS["search_restaurants"],
            handler=_search_restaurants,
        ),
        ToolSpec(
            name="get_restaurant_menu",
            description=(
                "Retrieve a restaurant's menu and backend-computed dietary/allergen "
                "compatibility metadata by restaurant_id. Treat missing compatibility "
                "metadata as unknown, not safe."
            ),
            input_schema=GetRestaurantMenuInput,
            safety_level=TOOL_SAFETY_LEVELS["get_restaurant_menu"],
            handler=_get_restaurant_menu,
        ),
        ToolSpec(
            name="search_dishes",
            description=(
                "Search dishes using optional filters while strictly enforcing the "
                "authenticated user's dietary and allergen restrictions on the backend."
            ),
            input_schema=SearchDishesInput,
            safety_level=TOOL_SAFETY_LEVELS["search_dishes"],
            handler=_search_dishes,
        ),
        ToolSpec(
            name="add_to_cart",
            description="Add a dish to the user's cart (single restaurant per cart).",
            input_schema=AddToCartInput,
            safety_level=TOOL_SAFETY_LEVELS["add_to_cart"],
            handler=_add_to_cart,
        ),
        ToolSpec(
            name="view_cart",
            description="Retrieve the user's current cart items and server-calculated totals.",
            input_schema=EmptyToolInput,
            safety_level=TOOL_SAFETY_LEVELS["view_cart"],
            handler=_view_cart,
        ),
        ToolSpec(
            name="update_cart_item",
            description="Update the quantity of a dish already in the user's cart.",
            input_schema=UpdateCartItemInput,
            safety_level=TOOL_SAFETY_LEVELS["update_cart_item"],
            handler=_update_cart_item,
        ),
        ToolSpec(
            name="remove_cart_item",
            description="Remove a dish from the user's cart.",
            input_schema=RemoveCartItemInput,
            safety_level=TOOL_SAFETY_LEVELS["remove_cart_item"],
            handler=_remove_cart_item,
        ),
        ToolSpec(
            name="place_order",
            description="Place an order from the current cart (requires explicit user confirmation).",
            input_schema=EmptyToolInput,
            safety_level=TOOL_SAFETY_LEVELS["place_order"],
            handler=_place_order,
        ),
        ToolSpec(
            name="list_orders",
            description="List the user's past orders, newest first, with pagination.",
            input_schema=ListOrdersInput,
            safety_level=TOOL_SAFETY_LEVELS["list_orders"],
            handler=_list_orders,
        ),
        ToolSpec(
            name="get_order_details",
            description="Retrieve full details and item snapshots for one user-owned order.",
            input_schema=OrderIdInput,
            safety_level=TOOL_SAFETY_LEVELS["get_order_details"],
            handler=_get_order_details,
        ),
        ToolSpec(
            name="cancel_order",
            description="Cancel a pending user-owned order (requires explicit user confirmation).",
            input_schema=OrderIdInput,
            safety_level=TOOL_SAFETY_LEVELS["cancel_order"],
            handler=_cancel_order,
        ),
    ]
    return {spec.name: spec for spec in specs}
