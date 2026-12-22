from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.auth import (
    TOKEN_TTL_ENV_VAR,
    compute_token_expiry,
    generate_token,
    get_current_user,
    hash_token,
)
from app.models.user import User


def test_create_token_and_get_profile(client: TestClient, auth_user: dict):
    response = client.get("/api/auth/me", headers=auth_user["headers"])

    assert response.status_code == 200
    assert response.json() == {
        "user_id": auth_user["user_id"],
        "city": "Bengaluru",
        "diet": "veg",
        "allergens": ["peanuts"],
        "budget": 800,
    }


def test_missing_bearer_token_rejected(client: TestClient):
    response = client.get("/api/auth/me")

    assert response.status_code == 401


def test_invalid_bearer_token_rejected(client: TestClient):
    response = client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer non-existent-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid authentication token"


def test_malformed_authorization_header_rejected(client: TestClient):
    response = client.get(
        "/api/auth/me",
        headers={"Authorization": "Basic abc123"},
    )

    assert response.status_code == 401


def test_multiple_tokens_isolated_to_distinct_profiles(
    client: TestClient,
    auth_user: dict,
    second_user: dict,
):
    assert auth_user["token"] != second_user["token"]
    assert auth_user["user_id"] != second_user["user_id"]

    p1 = client.get("/api/auth/me", headers=auth_user["headers"]).json()
    p2 = client.get("/api/auth/me", headers=second_user["headers"]).json()

    assert p1["city"] == "Bengaluru"
    assert p1["diet"] == "veg"
    assert p2["city"] == "Hyderabad"
    assert p2["diet"] == "nonveg"


def test_invalid_user_profile_payload_rejected(client: TestClient):
    bad_diet = client.post(
        "/api/eval/token",
        json={"city": "Delhi", "diet": "keto", "allergens": [], "budget": 500},
    )
    bad_budget = client.post(
        "/api/eval/token",
        json={"city": "Delhi", "diet": "veg", "allergens": [], "budget": 0},
    )

    assert bad_diet.status_code == 422
    assert bad_budget.status_code == 422


def test_token_generation_is_unpredictable_and_unique():
    tokens = [generate_token() for _ in range(100)]

    assert len(set(tokens)) == 100
    assert all(len(t) >= 40 for t in tokens)


def test_database_stores_only_token_hash_and_never_exposes_it(
    client: TestClient,
    db_session: Session,
    auth_user: dict,
):
    raw_token = auth_user["token"]
    expected_hash = hash_token(raw_token)

    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()
    assert user is not None
    assert user.token != raw_token
    assert user.token == expected_hash
    assert len(user.token) == 64

    # Presenting the stored hash itself as a bearer token must fail.
    hash_as_token = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {expected_hash}"},
    )
    assert hash_as_token.status_code == 401
    assert hash_as_token.json()["detail"] == "Invalid authentication token"
    assert expected_hash not in hash_as_token.text
    assert raw_token not in hash_as_token.text

    # Profile response never exposes raw token or hash.
    profile = client.get("/api/auth/me", headers=auth_user["headers"]).json()
    assert "token" not in profile
    assert "token_expires_at" not in profile


def test_whitespace_only_bearer_token_rejected(
    client: TestClient,
    db_session: Session,
):
    response = client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer    "},
    )

    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"

    # Also verify get_current_user's defensive guard when called directly.
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="   "),
            db=db_session,
        )
    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid authentication token"
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer"}


def test_expired_token_rejected_across_protected_routes(
    client: TestClient,
    db_session: Session,
    auth_user: dict,
):
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()
    user.token_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    db_session.commit()

    for path in ("/api/auth/me", "/api/cart/", "/api/orders/"):
        response = client.get(path, headers=auth_user["headers"])
        assert response.status_code == 401, (path, response.status_code)
        assert response.json()["detail"] == "Authentication token has expired"
        assert response.headers.get("www-authenticate") == "Bearer"


def test_configurable_token_ttl(monkeypatch: pytest.MonkeyPatch):
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    monkeypatch.setenv(TOKEN_TTL_ENV_VAR, "3600")
    assert compute_token_expiry(now=now) == now + timedelta(hours=1)

    monkeypatch.setenv(TOKEN_TTL_ENV_VAR, "0")
    assert compute_token_expiry(now=now) is None

    monkeypatch.setenv(TOKEN_TTL_ENV_VAR, "-5")
    with pytest.raises(ValueError):
        compute_token_expiry(now=now)

    monkeypatch.setenv(TOKEN_TTL_ENV_VAR, "not-an-int")
    with pytest.raises(ValueError):
        compute_token_expiry(now=now)


def test_eval_token_workflow_response_contract_preserved(
    client: TestClient,
    db_session: Session,
):
    res = client.post(
        "/api/eval/token",
        json={"city": "Pune", "diet": "jain", "allergens": ["nuts"], "budget": 600},
    )

    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {"user_id", "token", "profile"}
    assert body["profile"] == {
        "city": "Pune",
        "diet": "jain",
        "allergens": ["nuts"],
        "budget": 600,
    }

    user = db_session.query(User).filter(User.id == body["user_id"]).first()
    assert user.token == hash_token(body["token"])
    assert user.token_expires_at is not None

    # Newly issued token authenticates immediately.
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {body['token']}"})
    assert me.status_code == 200
    assert me.json()["user_id"] == body["user_id"]


def test_user_token_cannot_access_other_users_resources(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 1)])
    client.post("/api/cart/items?dish_id=D_TEST_2&quantity=2", headers=auth_user["headers"])

    assert client.get(f"/api/orders/{order['id']}", headers=second_user["headers"]).status_code == 404
    assert client.patch(f"/api/orders/{order['id']}/cancel", headers=second_user["headers"]).status_code == 404
    assert client.get("/api/cart/", headers=second_user["headers"]).json()["items"] == []
    assert client.get("/api/orders/", headers=second_user["headers"]).json() == []
