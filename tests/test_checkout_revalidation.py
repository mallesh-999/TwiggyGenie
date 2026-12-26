import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.order import Order, OrderItem
from app.models.restaurant import Restaurant
from app.models.user import User
from app.services.order_service import checkout_cart


@pytest.fixture
def checkout_catalog(db_session: Session):
    """Isolated restaurant and dish catalog for checkout revalidation tests."""
    r1 = Restaurant(
        id="R_CHK_1",
        name="Checkout Safety Kitchen",
        city="Bengaluru",
        cuisine="Multi-Cuisine",
        description="Test restaurant.",
        is_open=True,
        rating=4.5,
    )
    r2 = Restaurant(
        id="R_CHK_2",
        name="Other Kitchen",
        city="Bengaluru",
        cuisine="North Indian",
        description="Other restaurant.",
        is_open=True,
        rating=4.2,
    )
    db_session.add_all([r1, r2])
    db_session.flush()

    dishes = [
        Dish(
            id="DC_VEG_SAFE",
            restaurant_id="R_CHK_1",
            name="Safe Veg Khichdi",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=250,
            prep_minutes=12,
            rating=4.5,
        ),
        Dish(
            id="DC_NONVEG",
            restaurant_id="R_CHK_1",
            name="Chicken Tikka",
            veg_type="nonveg",
            jain_friendly=False,
            spice_level=3,
            allergens="",
            price=350,
            prep_minutes=18,
            rating=4.6,
        ),
        Dish(
            id="DC_GROUNDNUT",
            restaurant_id="R_CHK_1",
            name="Groundnut Salad",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="Groundnuts",
            price=180,
            prep_minutes=8,
            rating=4.2,
        ),
        Dish(
            id="DC_MISSING_ALLERGEN",
            restaurant_id="R_CHK_1",
            name="Chef Bowl",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=200,
            prep_minutes=10,
            rating=4.0,
        ),
        Dish(
            id="DC_UNKNOWN_ALLERGEN",
            restaurant_id="R_CHK_1",
            name="Seasonal Special",
            veg_type="veg",
            jain_friendly=True,
            spice_level=2,
            allergens="unknown",
            price=220,
            prep_minutes=12,
            rating=4.1,
        ),
        Dish(
            id="DC_OTHER_REST",
            restaurant_id="R_CHK_2",
            name="Other Paneer",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="dairy",
            price=240,
            prep_minutes=15,
            rating=4.3,
        ),
    ]
    db_session.add_all(dishes)
    db_session.commit()
    return {"r1": r1, "r2": r2}


def test_compatible_cart_checks_out_successfully(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["peanuts"])
    headers = user["headers"]

    add_res = client.post("/api/cart/items?dish_id=DC_VEG_SAFE&quantity=2", headers=headers)
    assert add_res.status_code == 200

    res = client.post("/api/orders/checkout?expected_total=500", headers=headers)
    assert res.status_code == 201
    body = res.json()
    assert body["total_price"] == 500
    assert len(body["items"]) == 1
    assert body["items"][0]["dish_id"] == "DC_VEG_SAFE"
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 0


def test_user_becomes_vegetarian_after_adding_nonveg_dish_blocks_checkout(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="nonveg", allergens=[])
    headers = user["headers"]

    assert client.post("/api/cart/items?dish_id=DC_NONVEG&quantity=1", headers=headers).status_code == 200
    cart_before = client.get("/api/cart/", headers=headers).json()

    # Profile changes to vegetarian after the dish was already added.
    db_user = db_session.query(User).filter(User.id == user["user_id"]).first()
    db_user.diet = "veg"
    db_session.commit()

    res = client.post("/api/orders/checkout?expected_total=350", headers=headers)
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "incompatible" in detail["message"].lower()
    assert "diet" not in detail
    assert "allergens" not in detail
    assert detail["incompatible_items"] == [
        {
            "dish_id": "DC_NONVEG",
            "dish_name": "Chicken Tikka",
            "diet_compatible": False,
            "allergen_compatible": True,
            "allergen_metadata_status": "known",
            "conflicting_allergens": [],
            "reasons": ["diet_incompatible"],
        }
    ]

    assert client.get("/api/cart/", headers=headers).json() == cart_before
    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0


def test_user_adds_allergen_restriction_after_adding_dish_blocks_checkout(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=[])
    headers = user["headers"]

    assert client.post("/api/cart/items?dish_id=DC_GROUNDNUT&quantity=1", headers=headers).status_code == 200
    cart_before = client.get("/api/cart/", headers=headers).json()

    # User adds peanut allergy using plural alias after dish is in cart.
    db_user = db_session.query(User).filter(User.id == user["user_id"]).first()
    db_user.allergens = ["PEANUTS"]
    db_session.commit()

    res = client.post("/api/orders/checkout", headers=headers)
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert detail["incompatible_items"] == [
        {
            "dish_id": "DC_GROUNDNUT",
            "dish_name": "Groundnut Salad",
            "diet_compatible": True,
            "allergen_compatible": False,
            "allergen_metadata_status": "known",
            "conflicting_allergens": ["peanut"],
            "reasons": ["allergen_conflict"],
        }
    ]
    assert client.get("/api/cart/", headers=headers).json() == cart_before
    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0


def test_missing_or_unknown_allergen_metadata_blocks_checkout(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["peanuts"])
    headers = user["headers"]

    # Seed pre-existing cart rows referencing dishes whose metadata becomes missing/unknown.
    db_session.execute(
        text("UPDATE dishes SET allergens = NULL WHERE id = 'DC_MISSING_ALLERGEN'")
    )
    db_session.add_all([
        CartItem(
            user_id=user["user_id"],
            restaurant_id="R_CHK_1",
            dish_id="DC_MISSING_ALLERGEN",
            quantity=1,
        ),
        CartItem(
            user_id=user["user_id"],
            restaurant_id="R_CHK_1",
            dish_id="DC_UNKNOWN_ALLERGEN",
            quantity=1,
        ),
    ])
    db_session.commit()

    cart_before = client.get("/api/cart/", headers=headers).json()

    res = client.post("/api/orders/checkout", headers=headers)
    assert res.status_code == 400
    by_id = {item["dish_id"]: item for item in res.json()["detail"]["incompatible_items"]}
    assert set(by_id.keys()) == {"DC_MISSING_ALLERGEN", "DC_UNKNOWN_ALLERGEN"}
    assert by_id["DC_MISSING_ALLERGEN"]["allergen_metadata_status"] == "missing"
    assert by_id["DC_MISSING_ALLERGEN"]["reasons"] == ["allergen_metadata_missing"]
    assert by_id["DC_UNKNOWN_ALLERGEN"]["allergen_metadata_status"] == "unknown"
    assert by_id["DC_UNKNOWN_ALLERGEN"]["reasons"] == ["allergen_metadata_unknown"]

    assert client.get("/api/cart/", headers=headers).json() == cart_before
    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0


def test_one_incompatible_item_blocks_entire_checkout_and_preserves_cart(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="nonveg", allergens=[])
    headers = user["headers"]

    assert client.post("/api/cart/items?dish_id=DC_VEG_SAFE&quantity=2", headers=headers).status_code == 200
    assert client.post("/api/cart/items?dish_id=DC_GROUNDNUT&quantity=1", headers=headers).status_code == 200
    cart_before = client.get("/api/cart/", headers=headers).json()

    # Now add peanut allergy so only one of the two items becomes incompatible.
    db_user = db_session.query(User).filter(User.id == user["user_id"]).first()
    db_user.allergens = ["peanut"]
    db_session.commit()

    res = client.post("/api/orders/checkout", headers=headers)
    assert res.status_code == 400
    incompatible = res.json()["detail"]["incompatible_items"]
    assert [i["dish_id"] for i in incompatible] == ["DC_GROUNDNUT"]

    # Entire cart (both safe and unsafe items) remains untouched, no order created.
    assert client.get("/api/cart/", headers=headers).json() == cart_before
    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0


def test_expected_total_mismatch_preserved_and_safety_runs_first(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=[])
    headers = user["headers"]

    assert client.post("/api/cart/items?dish_id=DC_VEG_SAFE&quantity=2", headers=headers).status_code == 200
    mismatch = client.post("/api/orders/checkout?expected_total=999", headers=headers)
    assert mismatch.status_code == 409
    assert "total has changed" in mismatch.json()["detail"].lower()
    assert db_session.query(Order).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 1

    # When dish becomes incompatible AND expected_total mismatches, safety rejection (400) wins.
    dish = db_session.query(Dish).filter(Dish.id == "DC_VEG_SAFE").first()
    dish.veg_type = "nonveg"
    db_session.commit()

    unsafe = client.post("/api/orders/checkout?expected_total=999", headers=headers)
    assert unsafe.status_code == 400
    assert "incompatible_items" in unsafe.json()["detail"]
    assert db_session.query(Order).count() == 0


def test_high_value_checkout_confirmation_flow_remains_intact(
    client: TestClient,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["peanuts"], budget=5000)
    headers = user["headers"]

    # Total = 10 * 250 = 2500 (above the 2000 high-value threshold).
    assert client.post("/api/cart/items?dish_id=DC_VEG_SAFE&quantity=10", headers=headers).status_code == 200

    # Stale expected_total is rejected with 409 and cart preserved.
    stale = client.post("/api/orders/checkout?expected_total=2000", headers=headers)
    assert stale.status_code == 409
    assert db_session.query(Order).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 1

    # Exact confirmed expected_total succeeds with price snapshot.
    confirmed = client.post("/api/orders/checkout?expected_total=2500", headers=headers)
    assert confirmed.status_code == 201
    body = confirmed.json()
    assert body["total_price"] == 2500
    assert body["items"][0]["quantity"] == 10
    assert body["items"][0]["unit_price"] == 250
    assert body["items"][0]["subtotal"] == 2500
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 0


def test_deleted_dish_and_corrupted_cart_relationships_fail_safely(
    client: TestClient,
    test_engine: Engine,
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user_deleted = user_factory(diet="veg", allergens=[])
    user_mismatch = user_factory(diet="veg", allergens=[])

    # Case 1: Cart row points to a dish deleted while foreign keys were disabled.
    with test_engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        try:
            conn.execute(
                text(
                    "INSERT INTO cart_items (user_id, restaurant_id, dish_id, quantity) "
                    "VALUES (:uid, 'R_CHK_1', 'DC_DELETED_GHOST', 1)"
                ),
                {"uid": user_deleted["user_id"]},
            )
        finally:
            conn.execute(text("PRAGMA foreign_keys=ON"))

    res_deleted = client.post("/api/orders/checkout", headers=user_deleted["headers"])
    assert res_deleted.status_code == 404
    assert "DC_DELETED_GHOST" in res_deleted.json()["detail"]
    assert db_session.query(Order).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == user_deleted["user_id"]).count() == 1

    # Case 2: Cart row restaurant_id does not match dish.restaurant_id.
    db_session.add(
        CartItem(
            user_id=user_mismatch["user_id"],
            restaurant_id="R_CHK_1",
            dish_id="DC_OTHER_REST",
            quantity=1,
        )
    )
    db_session.commit()

    res_mismatch = client.post("/api/orders/checkout", headers=user_mismatch["headers"])
    assert res_mismatch.status_code == 400
    assert "does not belong" in res_mismatch.json()["detail"].lower()
    assert db_session.query(Order).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == user_mismatch["user_id"]).count() == 1


def test_stale_user_object_revalidated_against_fresh_db_profile(
    db_session: Session,
    db_session_factory,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="nonveg", allergens=[])
    db_session.add(
        CartItem(
            user_id=user["user_id"],
            restaurant_id="R_CHK_1",
            dish_id="DC_NONVEG",
            quantity=1,
        )
    )
    db_session.commit()

    stale_user = db_session.query(User).filter(User.id == user["user_id"]).first()
    assert stale_user.diet == "nonveg"

    # Update the user's diet via an independent session so stale_user is outdated in memory.
    other_session = db_session_factory()
    try:
        fresh_user = other_session.query(User).filter(User.id == user["user_id"]).first()
        fresh_user.diet = "veg"
        other_session.commit()
    finally:
        other_session.close()

    with pytest.raises(HTTPException) as exc_info:
        checkout_cart(db=db_session, current_user=stale_user)
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["incompatible_items"][0]["dish_id"] == "DC_NONVEG"
    assert db_session.query(Order).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 1


def test_concurrent_cart_change_during_checkout_rolls_back(
    db_session: Session,
    checkout_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=[])
    db_session.add(
        CartItem(
            user_id=user["user_id"],
            restaurant_id="R_CHK_1",
            dish_id="DC_VEG_SAFE",
            quantity=1,
        )
    )
    db_session.commit()
    db_user = db_session.query(User).filter(User.id == user["user_id"]).first()

    original_flush = db_session.flush
    injected = False

    def flush_then_mutate_cart():
        nonlocal injected
        original_flush()
        if not injected:
            injected = True
            # Simulate a cart row changing between validation and atomic delete.
            # (On SQLite, a second connection hits the DB write lock after flush,
            # so we mutate directly inside the session to exercise the snapshot guard.)
            db_session.execute(
                text("UPDATE cart_items SET quantity = 5 WHERE user_id = :uid"),
                {"uid": user["user_id"]},
            )

    db_session.flush = flush_then_mutate_cart
    try:
        with pytest.raises(HTTPException) as exc_info:
            checkout_cart(db=db_session, current_user=db_user)
        assert exc_info.value.status_code == 409
        assert "cart changed during checkout" in exc_info.value.detail.lower()
    finally:
        db_session.flush = original_flush

    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0
    persisted = db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).first()
    assert persisted is not None
    assert persisted.quantity == 1
