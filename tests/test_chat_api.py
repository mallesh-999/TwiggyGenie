"""Focused API tests for serverless-safe authenticated chat and confirmation routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)
from app.main import app
from app.models.agent_session import AgentSession
from app.models.user import User
from app.routes import chat as chat_route


class _QueueProvider(LLMProvider):
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        self.calls.append(messages)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def override_provider():
    def _install(provider: LLMProvider):
        app.dependency_overrides[chat_route.get_chat_provider] = lambda: provider
        return provider

    try:
        yield _install
    finally:
        app.dependency_overrides.pop(chat_route.get_chat_provider, None)


def test_root_welcome_endpoint_preserved(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "Twiggy Genie" in res.json()["message"]


def test_chat_requires_valid_unexpired_bearer_token(
    client: TestClient,
    db_session: Session,
    auth_user: dict[str, Any],
    override_provider,
):
    override_provider(_QueueProvider([]))

    # Missing token -> 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/api/chat/confirm", json={"action": "confirm_first"}).status_code == 401
    assert client.post("/api/chat/cancel-confirm", json={"action": "confirm"}).status_code == 401

    # Invalid token -> 401
    bad_headers = {"Authorization": "Bearer totally-invalid-token"}
    assert client.post("/api/chat", json={"message": "hi"}, headers=bad_headers).status_code == 401

    # Expired token -> 401
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()
    user.token_expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db_session.commit()
    assert client.post("/api/chat", json={"message": "hi"}, headers=auth_user["headers"]).status_code == 401


def test_chat_persists_state_across_requests_and_isolates_users(
    client: TestClient,
    seeded_catalog: dict[str, Any],
    auth_user: dict[str, Any],
    second_user: dict[str, Any],
    override_provider,
):
    p1 = override_provider(
        _QueueProvider(
            [
                LLMResponse(tool_calls=[ToolCall(id="pf1", name="get_user_profile", arguments={})]),
                LLMResponse(content="Profile loaded for Bengaluru."),
            ]
        )
    )
    r1 = client.post("/api/chat", json={"message": "Check my profile"}, headers=auth_user["headers"])
    assert r1.status_code == 200
    assert r1.json()["reply"] == "Profile loaded for Bengaluru."
    assert auth_user["token"] not in r1.text

    # Client-supplied user_id is strictly rejected (extra="forbid").
    bad = client.post(
        "/api/chat",
        json={"message": "hi", "user_id": second_user["user_id"]},
        headers=auth_user["headers"],
    )
    assert bad.status_code == 422

    # Separate API request for user 1 restores prior turn and pinned profile.
    p2 = override_provider(_QueueProvider([LLMResponse(content="Yes, you are in Bengaluru.")]))
    r2 = client.post("/api/chat", json={"message": "What city am I in?"}, headers=auth_user["headers"])
    assert r2.status_code == 200
    sent_to_p2 = p2.calls[0]
    assert '"city": "Bengaluru"' in sent_to_p2[0].content
    assert any(m.role == "user" and m.content == "Check my profile" for m in sent_to_p2)

    # User 2's request sees zero state from user 1.
    p3 = override_provider(_QueueProvider([LLMResponse(content="Hello new user.")]))
    r3 = client.post("/api/chat", json={"message": "Hi"}, headers=second_user["headers"])
    assert r3.status_code == 200
    sent_to_p3 = p3.calls[0]
    assert '"city": "Bengaluru"' not in sent_to_p3[0].content
    assert all(m.content != "Check my profile" for m in sent_to_p3)
    assert p1.calls


def test_checkout_confirm_decline_and_high_value_two_stage_flow(
    client: TestClient,
    seeded_catalog: dict[str, Any],
    auth_user: dict[str, Any],
    override_provider,
):
    headers = auth_user["headers"]

    # 1. Normal checkout: initiate then decline -> 0 orders.
    override_provider(
        _QueueProvider(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="a1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 1}),
                        ToolCall(id="p1", name="place_order", arguments={}),
                    ]
                ),
                LLMResponse(content="Please confirm your ₹180 order."),
            ]
        )
    )
    r_init = client.post("/api/chat", json={"message": "Order masala dosa"}, headers=headers)
    assert r_init.status_code == 200
    assert r_init.json()["pending_checkout"]["expected_total"] == 180
    assert client.get("/api/orders/", headers=headers).json() == []

    r_decline = client.post("/api/chat/confirm", json={"action": "decline"}, headers=headers)
    assert r_decline.status_code == 200
    assert r_decline.json()["status"] == "declined"
    assert r_decline.json()["pending_checkout"] is None
    assert client.get("/api/orders/", headers=headers).json() == []

    # 2. Normal checkout: confirm_first places order #1.
    override_provider(
        _QueueProvider(
            [
                LLMResponse(tool_calls=[ToolCall(id="p2", name="place_order", arguments={})]),
                LLMResponse(content="Please confirm your ₹180 order."),
            ]
        )
    )
    assert client.post("/api/chat", json={"message": "Check out"}, headers=headers).status_code == 200
    r_ok = client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "placed"
    assert r_ok.json()["order"]["total_price"] == 180

    # 3. High-value checkout (12 * 180 = 2160 > 2000): requires confirm_first then confirm_high_value.
    override_provider(
        _QueueProvider(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="h1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 12}),
                        ToolCall(id="h2", name="place_order", arguments={}),
                    ]
                ),
                LLMResponse(content="Confirm ₹2160 high-value order."),
            ]
        )
    )
    r_hv = client.post("/api/chat", json={"message": "Order 12 dosas"}, headers=headers)
    assert r_hv.status_code == 200
    assert r_hv.json()["pending_checkout"]["requires_high_value_reconfirm"] is True

    # Calling confirm_high_value before confirm_first is rejected (409).
    assert (
        client.post("/api/chat/confirm", json={"action": "confirm_high_value"}, headers=headers).status_code
        == 409
    )

    # First confirmation advances state without placing an order.
    r_step1 = client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers)
    assert r_step1.status_code == 200
    assert r_step1.json()["status"] == "high_value_confirmation_required"
    assert r_step1.json()["pending_checkout"]["first_confirmed"] is True
    assert len(client.get("/api/orders/", headers=headers).json()) == 1

    # Repeating confirm_first is rejected (409).
    assert (
        client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers).status_code
        == 409
    )

    # Second confirmation completes order #2.
    r_step2 = client.post("/api/chat/confirm", json={"action": "confirm_high_value"}, headers=headers)
    assert r_step2.status_code == 200
    assert r_step2.json()["status"] == "placed"
    assert r_step2.json()["order"]["total_price"] == 2160


def test_cancel_confirm_decline_and_missing_or_expired_confirmations(
    client: TestClient,
    db_session_factory: sessionmaker[Session],
    seeded_catalog: dict[str, Any],
    auth_user: dict[str, Any],
    place_order,
    override_provider,
):
    headers = auth_user["headers"]
    order = place_order(headers, [("D_TEST_1", 1)])

    # Missing pending confirmations return 409.
    assert client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers).status_code == 409
    assert client.post("/api/chat/cancel-confirm", json={"action": "confirm"}, headers=headers).status_code == 409

    # Decline cancellation leaves order pending.
    override_provider(
        _QueueProvider(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="cancel_order", arguments={"order_id": order["id"]})]),
                LLMResponse(content="Confirm cancellation."),
            ]
        )
    )
    assert client.post("/api/chat", json={"message": f"Cancel {order['id']}"}, headers=headers).status_code == 200
    r_decl = client.post("/api/chat/cancel-confirm", json={"action": "decline"}, headers=headers)
    assert r_decl.status_code == 200
    assert r_decl.json()["status"] == "declined"
    assert client.get(f"/api/orders/{order['id']}", headers=headers).json()["status"] == "pending"

    # Confirm cancellation succeeds.
    override_provider(
        _QueueProvider(
            [
                LLMResponse(tool_calls=[ToolCall(id="c2", name="cancel_order", arguments={"order_id": order["id"]})]),
                LLMResponse(content="Confirm cancellation."),
            ]
        )
    )
    assert client.post("/api/chat", json={"message": f"Cancel {order['id']}"}, headers=headers).status_code == 200
    r_ok = client.post("/api/chat/cancel-confirm", json={"action": "confirm"}, headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "cancelled"

    # Expired pending_checkout is rejected safely (409).
    with db_session_factory() as db:
        row = db.query(AgentSession).filter(AgentSession.user_id == auth_user["user_id"]).first()
        row.pending_checkout = {
            "user_id": auth_user["user_id"],
            "cart_fingerprint": "0" * 64,
            "expected_total": 180,
            "expires_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
            "consumed": False,
        }
        db.commit()
    assert client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers).status_code == 409


def test_provider_failure_preserves_pending_checkout_and_db_failure_returns_500(
    client: TestClient,
    seeded_catalog: dict[str, Any],
    auth_user: dict[str, Any],
    override_provider,
    monkeypatch: pytest.MonkeyPatch,
):
    headers = auth_user["headers"]
    override_provider(
        _QueueProvider(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="a1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 1}),
                        ToolCall(id="p1", name="place_order", arguments={}),
                    ]
                ),
                LLMResponse(content="Please confirm your ₹180 order."),
            ]
        )
    )
    assert client.post("/api/chat", json={"message": "Order dosa"}, headers=headers).status_code == 200

    # Provider failure returns 502 and does NOT wipe pending checkout confirmation.
    override_provider(_QueueProvider([LLMProviderError("simulated outage", status_code=503)]))
    r_fail = client.post("/api/chat", json={"message": "hello?"}, headers=headers)
    assert r_fail.status_code == 502

    # Pending checkout survived and can still be confirmed cleanly.
    r_confirm = client.post("/api/chat/confirm", json={"action": "confirm_first"}, headers=headers)
    assert r_confirm.status_code == 200
    assert r_confirm.json()["status"] == "placed"

    # Session persistence failure must return 500, never a false 200 success.
    def fail_save(*_args, **_kwargs):
        raise SQLAlchemyError("simulated write error")

    monkeypatch.setattr(chat_route, "save_agent_session", fail_save)
    override_provider(_QueueProvider([LLMResponse(content="Hi there")]))
    r_db_err = client.post("/api/chat", json={"message": "hi"}, headers=headers)
    assert r_db_err.status_code == 500
    assert "simulated write error" not in r_db_err.text
