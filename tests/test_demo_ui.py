"""Focused tests for the minimal browser demo interface served at /demo."""

from fastapi.testclient import TestClient


def test_demo_route_serves_html_interface(client: TestClient):
    res = client.get("/demo")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")

    html = res.text
    assert "TwiggyGenie" in html
    assert "Demo Ordering Assistant" in html
    assert "/api/eval/token" in html
    assert "/api/chat" in html
    assert "/api/chat/confirm" in html
    assert "/api/chat/cancel-confirm" in html
    assert "confirm_first" in html
    assert "confirm_high_value" in html
    assert "decline" in html
    # Safety checks: no innerHTML usage, no hardcoded API key patterns, no token in URL query.
    assert "innerHTML" not in html
    assert "AIza" not in html
    assert "?token=" not in html


def test_root_welcome_json_remains_unchanged(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert res.json() == {"message": "Welcome to Twiggy Genie API!"}
