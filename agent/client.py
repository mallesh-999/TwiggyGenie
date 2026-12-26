"""Reusable HTTP client for communicating with the TwiggyGenie FastAPI backend."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from agent.config import AgentConfig


class BackendAPIError(Exception):
    """Safe error raised on backend HTTP errors or transport failures.

    Never stores or exposes authentication tokens or raw Authorization headers.
    """

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code

    def __repr__(self) -> str:
        return f"BackendAPIError(status_code={self.status_code!r}, detail={self.detail!r})"


class TwiggyBackendClient:
    """Server-side client holding bearer authentication strictly in memory."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        bearer_token: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config if config is not None else AgentConfig()
        self._bearer_token = bearer_token.strip() if bearer_token else None
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self.config.backend_base_url,
                timeout=self.config.request_timeout_seconds,
            )
        )

    def __repr__(self) -> str:
        auth_state = "configured" if self._bearer_token else "unset"
        return (
            f"TwiggyBackendClient(base_url={self.config.backend_base_url!r}, "
            f"auth={auth_state!r})"
        )

    def __enter__(self) -> TwiggyBackendClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _build_headers(self, requires_auth: bool) -> dict[str, str]:
        if not requires_auth:
            return {}
        if not self._bearer_token:
            raise BackendAPIError(
                detail="Authentication token is not configured",
                status_code=401,
            )
        return {"Authorization": f"Bearer {self._bearer_token}"}

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and "detail" in payload:
                detail = payload["detail"]
                return detail if isinstance(detail, str) else str(detail)
        except ValueError:
            pass
        return f"Backend request failed with status {response.status_code}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        requires_auth: bool = True,
    ) -> Any:
        headers = self._build_headers(requires_auth=requires_auth)
        try:
            response = self._client.request(
                method,
                path,
                params=params,
                headers=headers,
            )
        except httpx.RequestError:
            # Suppress exception chaining so raw request headers are never in tracebacks.
            raise BackendAPIError(
                detail="Unable to reach the TwiggyGenie backend service",
                status_code=None,
            ) from None

        if response.status_code >= 400:
            raise BackendAPIError(
                detail=self._extract_error_detail(response),
                status_code=response.status_code,
            )

        try:
            return response.json()
        except ValueError:
            raise BackendAPIError(
                detail="Backend returned an invalid JSON response",
                status_code=response.status_code,
            ) from None

    # --- Public / Auth ---

    def get_user_profile(self) -> dict[str, Any]:
        return self._request("GET", "/api/auth/me", requires_auth=True)

    # --- Restaurants & Dishes ---

    def search_restaurants(
        self,
        *,
        query: str | None = None,
        city: str | None = None,
        cuisine: str | None = None,
        is_open: bool | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if query is not None and query.strip():
            params["query"] = query.strip()
        if city is not None:
            params["city"] = city
        if cuisine is not None:
            params["cuisine"] = cuisine
        if is_open is not None:
            params["is_open"] = is_open
        return self._request(
            "GET",
            "/api/restaurants/",
            params=params or None,
            requires_auth=False,
        )

    @staticmethod
    def _encode_path_segment(value: str) -> str:
        return quote(value, safe="")

    def get_restaurant_menu(self, restaurant_id: str) -> dict[str, Any]:
        encoded_id = self._encode_path_segment(restaurant_id)
        return self._request(
            "GET",
            f"/api/restaurants/{encoded_id}/menu",
            requires_auth=True,
        )

    def search_dishes(
        self,
        *,
        query: str | None = None,
        city: str | None = None,
        restaurant_id: str | None = None,
        max_price: int | None = None,
        spice_min: int | None = None,
        spice_max: int | None = None,
        max_prep_minutes: int | None = None,
        diet: str | None = None,
        exclude_allergens: list[str] | None = None,
        only_open: bool = True,
        limit: int = 20,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"only_open": only_open, "limit": limit}
        if query is not None:
            params["query"] = query
        if city is not None:
            params["city"] = city
        if restaurant_id is not None:
            params["restaurant_id"] = restaurant_id
        if max_price is not None:
            params["max_price"] = max_price
        if spice_min is not None:
            params["spice_min"] = spice_min
        if spice_max is not None:
            params["spice_max"] = spice_max
        if max_prep_minutes is not None:
            params["max_prep_minutes"] = max_prep_minutes
        if diet is not None:
            params["diet"] = diet
        if exclude_allergens:
            params["exclude_allergens"] = exclude_allergens
        return self._request("GET", "/api/dishes/search", params=params, requires_auth=True)

    # --- Cart ---

    def add_to_cart(self, dish_id: str, quantity: int) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/cart/items",
            params={"dish_id": dish_id, "quantity": quantity},
            requires_auth=True,
        )

    def view_cart(self) -> dict[str, Any]:
        return self._request("GET", "/api/cart/", requires_auth=True)

    def update_cart_item(self, dish_id: str, quantity: int) -> dict[str, Any]:
        encoded_id = self._encode_path_segment(dish_id)
        return self._request(
            "PUT",
            f"/api/cart/items/{encoded_id}",
            params={"quantity": quantity},
            requires_auth=True,
        )

    def remove_cart_item(self, dish_id: str) -> dict[str, Any]:
        encoded_id = self._encode_path_segment(dish_id)
        return self._request(
            "DELETE",
            f"/api/cart/items/{encoded_id}",
            requires_auth=True,
        )

    # --- Orders ---

    def place_order(self, *, expected_total: int | None = None) -> dict[str, Any]:
        params = {"expected_total": expected_total} if expected_total is not None else None
        return self._request(
            "POST",
            "/api/orders/checkout",
            params=params,
            requires_auth=True,
        )

    def list_orders(self, *, skip: int = 0, limit: int = 20) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/orders/",
            params={"skip": skip, "limit": limit},
            requires_auth=True,
        )

    def get_order_details(self, order_id: int) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/orders/{order_id}",
            requires_auth=True,
        )

    def cancel_order(self, order_id: int) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/orders/{order_id}/cancel",
            requires_auth=True,
        )
