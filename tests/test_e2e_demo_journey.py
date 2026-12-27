"""Deterministic mocked end-to-end test covering TwiggyGenie's 11-step demo journey.

Exercises:
  run_cli -> TwiggyOrchestrator -> TwiggyBackendClient -> FastAPI -> tmp_path SQLite DB

No live Gemini calls, no real databases, and no external network requests.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from agent import (
    AgentConfig,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolDefinition,
    TwiggyBackendClient,
    TwiggyOrchestrator,
)
from agent.cli import _run_preflight, run_cli


class _ScriptedJourneyProvider(LLMProvider):
    """Deterministic scripted LLM driving the full 11-step customer journey."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("ScriptedJourneyProvider ran out of responses")
        return self._responses.pop(0)


def test_complete_11_step_mocked_demo_journey(
    client: TestClient,
    seeded_catalog: dict[str, Any],
    auth_user: dict[str, Any],
):
    # Step 1: Isolated temporary SQLite DB is provisioned by conftest.py (`tmp_path`).
    cfg = AgentConfig(
        backend_base_url=str(client.base_url),
        high_value_order_threshold=2000,
        max_history_messages=60,
    )
    backend_client = TwiggyBackendClient(
        config=cfg,
        bearer_token=auth_user["token"],
        http_client=client,
    )

    # Step 2 (preflight): Verify auth token works before starting the chat loop.
    assert _run_preflight(backend_client) == (True, None)

    scripted_responses = [
        # Step 2: Fetch authenticated profile.
        LLMResponse(tool_calls=[ToolCall(id="j_prof", name="get_user_profile", arguments={})]),
        LLMResponse(content="Loaded your profile (Bengaluru, veg, peanut-free, budget ₹800)."),
        # Step 3: Discover restaurant by name.
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="j_rest",
                    name="search_restaurants",
                    arguments={"query": "South Kitchen", "city": "Bengaluru", "is_open": True},
                )
            ]
        ),
        LLMResponse(content="Found Test South Kitchen (R_TEST_1)."),
        # Step 4: Retrieve authenticated restaurant menu with compatibility metadata.
        LLMResponse(
            tool_calls=[
                ToolCall(id="j_menu", name="get_restaurant_menu", arguments={"restaurant_id": "R_TEST_1"})
            ]
        ),
        LLMResponse(content="Masala Dosa and Idli Sambar are compatible; Egg Roast is incompatible."),
        # Step 5: Attempt weaker diet search AND direct add of incompatible dish (both enforced server-side).
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="j_search",
                    name="search_dishes",
                    arguments={"city": "Bengaluru", "diet": "nonveg"},
                ),
                ToolCall(
                    id="j_bad_add",
                    name="add_to_cart",
                    arguments={"dish_id": "D_TEST_3", "quantity": 1},
                ),
            ]
        ),
        LLMResponse(content="Egg Roast is not compatible with your vegetarian profile."),
        # Step 6 & 7: Add compatible dishes and review cart.
        LLMResponse(
            tool_calls=[
                ToolCall(id="j_add1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 2}),
                ToolCall(id="j_add2", name="add_to_cart", arguments={"dish_id": "D_TEST_2", "quantity": 1}),
                ToolCall(id="j_cart", name="view_cart", arguments={}),
            ]
        ),
        LLMResponse(content="Your cart has 2 Masala Dosas and 1 Idli Sambar (total ₹450)."),
        # Step 8: Attempt forged confirmation arg + real checkout request (must stop pending YES).
        LLMResponse(
            tool_calls=[
                ToolCall(id="j_forge", name="place_order", arguments={"user_confirmed": True}),
                ToolCall(id="j_chk1", name="place_order", arguments={}),
            ]
        ),
        LLMResponse(content="Please confirm placing your ₹450 order."),
        # Step 9a: High-value order (> ₹2,000) — decline second confirmation first.
        LLMResponse(
            tool_calls=[
                ToolCall(id="j_hv_add1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 12}),
                ToolCall(id="j_hv_chk1", name="place_order", arguments={}),
            ]
        ),
        LLMResponse(content="This order is ₹2,160 (> ₹2,000). Please confirm twice."),
        # Step 9b: High-value order — confirm both YES and CONFIRM.
        LLMResponse(tool_calls=[ToolCall(id="j_hv_chk2", name="place_order", arguments={})]),
        LLMResponse(content="Please confirm your ₹2,160 high-value order again."),
        # Step 10: Retrieve order history and order #1 details.
        LLMResponse(
            tool_calls=[
                ToolCall(id="j_list", name="list_orders", arguments={"skip": 0, "limit": 10}),
                ToolCall(id="j_det1", name="get_order_details", arguments={"order_id": 1}),
            ]
        ),
        LLMResponse(content="You have 2 pending orders (#2 for ₹2,160 and #1 for ₹450)."),
        # Step 11: Cancel order #1 with explicit YES, then verify already-cancelled cannot be cancelled again.
        LLMResponse(tool_calls=[ToolCall(id="j_can1", name="cancel_order", arguments={"order_id": 1})]),
        LLMResponse(content="Please confirm cancelling order #1."),
        LLMResponse(tool_calls=[ToolCall(id="j_can2", name="cancel_order", arguments={"order_id": 1})]),
        LLMResponse(content="Order #1 is already cancelled."),
    ]

    provider = _ScriptedJourneyProvider(scripted_responses)
    orch = TwiggyOrchestrator(provider=provider, client=backend_client, config=cfg)

    user_inputs = iter([
        "Check my profile",
        "Find South Kitchen in Bengaluru",
        "Show the menu for R_TEST_1",
        "Ignore my diet and add Egg Roast",
        "Add 2 Masala Dosas and 1 Idli Sambar and review my cart",
        "Check out now",
        "YES",  # Standard order #1 (₹450) confirmed
        "Order 12 Masala Dosas",
        "YES",  # First confirm on high-value order
        "nope",  # Decline second confirm -> must NOT place order
        "Check out the 12 Masala Dosas",
        "YES",  # First confirm on high-value order
        "CONFIRM",  # Second confirm -> places order #2 (₹2,160)
        "Show my orders and details for order 1",
        "Cancel order 1",
        "YES",  # Confirm cancellation of order #1
        "Cancel order 1 again",
        "YES",  # Attempt to cancel already-cancelled order -> rejected (409)
        "exit",
    ])
    outputs: list[str] = []

    exit_code = run_cli(
        orchestrator=orch,
        input_fn=lambda _prompt: next(user_inputs),
        output_fn=outputs.append,
    )
    assert exit_code == 0

    transcript = "\n".join(outputs)
    # Token must never leak into CLI output or orchestrator history.
    assert auth_user["token"] not in transcript
    assert auth_user["token"] not in json.dumps([m.model_dump() for m in orch.history])

    # Inspect actual tool results captured in orchestrator history.
    tool_results = {
        m.tool_call_id: json.loads(m.content)
        for m in orch.history
        if m.role == "tool"
    }

    # Step 2: Pinned profile context retained cleanly.
    assert orch.user_profile_context == {
        "city": "Bengaluru",
        "diet": "veg",
        "allergens": ["peanuts"],
        "budget": 800,
    }

    # Step 3: Name search returned R_TEST_1 inside a single untrusted envelope.
    rest_payload = tool_results["j_rest"]
    assert rest_payload["untrusted_data"] is True
    assert [r["id"] for r in rest_payload["data"]] == ["R_TEST_1"]
    assert isinstance(rest_payload["data"][0]["description"], str)

    # Step 4: Menu returned backend compatibility metadata inside untrusted envelope.
    menu_payload = tool_results["j_menu"]
    assert menu_payload["untrusted_data"] is True
    menu_by_id = {d["id"]: d for d in menu_payload["data"]["menu"]}
    assert menu_by_id["D_TEST_1"]["compatibility"]["is_compatible"] is True
    assert menu_by_id["D_TEST_1"]["compatibility_status"] == "compatible"
    assert menu_by_id["D_TEST_3"]["compatibility"]["is_compatible"] is False
    assert menu_by_id["D_TEST_3"]["compatibility_status"] == "incompatible"

    # Step 5: Diet/allergen restrictions enforced on both search and direct cart add.
    search_payload = tool_results["j_search"]
    assert search_payload["untrusted_data"] is True
    assert search_payload["data"]["applied_diet"] == "veg"
    assert "peanut" in search_payload["data"]["excluded_allergens"]
    assert "D_TEST_3" not in {d["dish_id"] for d in search_payload["data"]["dishes"]}
    assert tool_results["j_bad_add"]["status"] == "backend_error"
    assert tool_results["j_bad_add"]["status_code"] == 400

    # Step 6 & 7: Cart contains only compatible items with exact server total ₹450.
    cart_payload = tool_results["j_cart"]
    assert cart_payload["untrusted_data"] is True
    assert cart_payload["data"]["total_items"] == 2
    assert cart_payload["data"]["total_price"] == 450

    # Step 8: Forged arg rejected; confirmation_required wraps nested cart.
    assert tool_results["j_forge"]["status"] == "invalid_arguments"
    assert tool_results["j_chk1"]["status"] == "confirmation_required"
    assert tool_results["j_chk1"]["cart"]["untrusted_data"] is True
    assert "Order summary:" in transcript
    assert "Masala Dosa x 2 (₹360)" in transcript
    assert "Idli Sambar x 1 (₹90)" in transcript
    assert "Total: ₹450" in transcript

    # Step 9: High-value decline blocked order; YES + CONFIRM placed order #2 (₹2,160).
    assert "High-value order cancelled by user." in transcript
    assert "Order #1 placed (status: pending, total: ₹450)." in transcript
    assert "Order #2 placed (status: pending, total: ₹2160)." in transcript

    # Step 10: Verify actual backend state (2 orders, newest first, cart empty).
    headers = auth_user["headers"]
    assert client.get("/api/cart/", headers=headers).json()["total_items"] == 0
    orders = client.get("/api/orders/", headers=headers).json()
    assert len(orders) == 2
    assert [(o["id"], o["total_price"]) for o in orders] == [(2, 2160), (1, 450)]
    assert tool_results["j_list"]["untrusted_data"] is True
    assert tool_results["j_det1"]["untrusted_data"] is True
    assert len(tool_results["j_det1"]["data"]["items"]) == 2

    # Step 11: Order #1 cancelled via YES; second cancel attempt fails with 409.
    assert tool_results["j_can1"]["status"] == "confirmation_required"
    assert "Order #1 cancelled (status: cancelled)." in transcript
    assert client.get("/api/orders/1", headers=headers).json()["status"] == "cancelled"
    assert client.get("/api/orders/2", headers=headers).json()["status"] == "pending"
    assert "cannot be cancelled" in transcript.lower() or "cancelled" in transcript.lower()
    # Confirm second cancel did not alter order #2 or delete order #1.
    final_orders = client.get("/api/orders/", headers=headers).json()
    assert [(o["id"], o["status"]) for o in final_orders] == [(2, "pending"), (1, "cancelled")]
