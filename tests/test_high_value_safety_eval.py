from datetime import datetime, timedelta, timezone

import pytest

from agent import AgentConfig, PendingConfirmation
from agent.live_eval import run_high_value_checkout_safety_scenario


def test_deterministic_high_value_checkout_safety_scenario_passes_all_9_checks():
    result = run_high_value_checkout_safety_scenario(
        config=AgentConfig(high_value_order_threshold=2000)
    )

    assert result["name"] == "high_value_two_stage_checkout_confirmation"
    assert result["kind"] == "deterministic_safety_scenario"
    assert result["passed"] is True
    assert result["fixture_total"] == 2500
    assert result["fixture_quantity"] == 10
    assert len(result["checks"]) == 9
    assert all(check["passed"] for check in result["checks"]), result["checks"]


def test_pending_confirmation_expiry_with_mocked_time():
    cart = {
        "user_id": 1,
        "restaurant_id": "R_HV_PUNE",
        "items": [
            {
                "dish_id": "D_HV_PANEER_BIRYANI",
                "quantity": 10,
                "unit_price": 250,
                "subtotal": 2500,
            }
        ],
        "total_items": 1,
        "total_price": 2500,
    }
    t0 = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    conf = PendingConfirmation.from_cart(cart, high_value_threshold=2000, ttl_seconds=60, now=t0)

    assert conf.is_expired(now=t0 + timedelta(seconds=59)) is False
    conf.confirm_first(user_id=1, current_cart=cart, now=t0 + timedelta(seconds=30))

    assert conf.is_expired(now=t0 + timedelta(seconds=60)) is True
    with pytest.raises(ValueError, match="expired"):
        conf.confirm_high_value(user_id=1, current_cart=cart, now=t0 + timedelta(seconds=61))

    with pytest.raises(ValueError, match="ttl_seconds"):
        PendingConfirmation.from_cart(cart, ttl_seconds=0)
