import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.main import app
from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.order import Order, OrderItem, OrderStatus
from app.models.user import User
from app.services.order_service import (
    ALLOWED_STATUS_TRANSITIONS,
    cancel_user_order,
    checkout_cart,
    update_order_status,
)


def test_successful_checkout_clears_cart_and_calculates_totals(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 2), ("D_TEST_2", 3)])

    assert order["user_id"] == auth_user["user_id"]
    assert order["restaurant_id"] == "R_TEST_1"
    assert order["status"] == "pending"
    assert order["total_price"] == (180 * 2) + (90 * 3)
    assert len(order["items"]) == 2

    by_dish = {i["dish_id"]: i for i in order["items"]}
    assert by_dish["D_TEST_1"]["dish_name"] == "Masala Dosa"
    assert by_dish["D_TEST_1"]["unit_price"] == 180
    assert by_dish["D_TEST_1"]["subtotal"] == 360
    assert by_dish["D_TEST_2"]["dish_name"] == "Idli Sambar"
    assert by_dish["D_TEST_2"]["unit_price"] == 90
    assert by_dish["D_TEST_2"]["subtotal"] == 270

    # Cart cleared after checkout
    cart = client.get("/api/cart/", headers=auth_user["headers"]).json()
    assert cart["total_items"] == 0
    assert cart["items"] == []


def test_empty_cart_checkout_rejected(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    res = client.post("/api/orders/checkout", headers=auth_user["headers"])

    assert res.status_code == 400
    assert res.json()["detail"] == "Cart is empty"


def test_multi_restaurant_checkout_rejected_and_cart_preserved(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    # Seed pre-existing multi-restaurant rows directly to test checkout's guard.
    db_session.add_all([
        CartItem(
            user_id=auth_user["user_id"],
            restaurant_id="R_TEST_1",
            dish_id="D_TEST_1",
            quantity=1,
        ),
        CartItem(
            user_id=auth_user["user_id"],
            restaurant_id="R_TEST_2",
            dish_id="D_TEST_4",
            quantity=1,
        ),
    ])
    db_session.commit()

    res = client.post("/api/orders/checkout", headers=auth_user["headers"])

    assert res.status_code == 400
    assert "multiple restaurants" in res.json()["detail"].lower()
    assert db_session.query(CartItem).filter(CartItem.user_id == auth_user["user_id"]).count() == 2


def test_closed_restaurant_checkout_rejected_and_cart_preserved(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    db_session.add(
        CartItem(
            user_id=auth_user["user_id"],
            restaurant_id="R_TEST_3",
            dish_id="D_TEST_5",
            quantity=2,
        )
    )
    db_session.commit()

    res = client.post("/api/orders/checkout", headers=auth_user["headers"])

    assert res.status_code == 400
    assert "closed" in res.json()["detail"].lower()
    assert db_session.query(CartItem).filter(CartItem.user_id == auth_user["user_id"]).count() == 1


def test_snapshot_preserved_after_menu_update(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 2)])

    # Mutate menu item after order creation
    dish = db_session.query(Dish).filter(Dish.id == "D_TEST_1").first()
    dish.name = "Renamed Dosa"
    dish.price = 999
    db_session.commit()

    fetched = client.get(f"/api/orders/{order['id']}", headers=auth_user["headers"])
    assert fetched.status_code == 200
    data = fetched.json()
    assert data["total_price"] == 360
    assert data["items"][0]["dish_name"] == "Masala Dosa"
    assert data["items"][0]["unit_price"] == 180
    assert data["items"][0]["subtotal"] == 360


def test_duplicate_cart_rows_prevented_by_unique_constraint(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    from sqlalchemy.exc import IntegrityError

    db_session.add_all([
        CartItem(user_id=auth_user["user_id"], restaurant_id="R_TEST_1", dish_id="D_TEST_1", quantity=1),
        CartItem(user_id=auth_user["user_id"], restaurant_id="R_TEST_1", dish_id="D_TEST_1", quantity=2),
    ])
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
    assert db_session.query(CartItem).filter(CartItem.user_id == auth_user["user_id"]).count() == 0


def test_checkout_rollback_preserves_cart_on_db_error(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    client.post(
        "/api/cart/items?dish_id=D_TEST_1&quantity=2",
        headers=auth_user["headers"],
    )
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()

    original_commit = db_session.commit

    def fail_commit():
        raise OperationalError("COMMIT", {}, Exception("simulated db error"))

    db_session.commit = fail_commit
    try:
        with pytest.raises(HTTPException) as exc_info:
            checkout_cart(db=db_session, current_user=user)
        assert exc_info.value.status_code == 500
    finally:
        db_session.commit = original_commit

    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0
    assert db_session.query(CartItem).filter(CartItem.user_id == auth_user["user_id"]).count() == 1


def test_order_history_newest_first_and_pagination(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
    place_order,
):
    o1 = place_order(second_user["headers"], [("D_TEST_1", 1)])
    o2 = place_order(second_user["headers"], [("D_TEST_2", 2)])
    o3 = place_order(second_user["headers"], [("D_TEST_3", 1)])
    other = place_order(auth_user["headers"], [("D_TEST_4", 1)])

    history = client.get("/api/orders/", headers=second_user["headers"]).json()
    assert [o["id"] for o in history] == [o3["id"], o2["id"], o1["id"]]
    assert other["id"] not in [o["id"] for o in history]
    assert set(history[0].keys()) == {
        "id",
        "user_id",
        "restaurant_id",
        "total_price",
        "status",
        "created_at",
    }

    page1 = client.get("/api/orders/?skip=0&limit=2", headers=second_user["headers"]).json()
    page2 = client.get("/api/orders/?skip=2&limit=2", headers=second_user["headers"]).json()
    page3 = client.get("/api/orders/?skip=10&limit=2", headers=second_user["headers"]).json()
    assert [o["id"] for o in page1] == [o3["id"], o2["id"]]
    assert [o["id"] for o in page2] == [o1["id"]]
    assert page3 == []

    assert client.get("/api/orders/?skip=-1", headers=second_user["headers"]).status_code == 422
    assert client.get("/api/orders/?limit=0", headers=second_user["headers"]).status_code == 422
    assert client.get("/api/orders/?limit=101", headers=second_user["headers"]).status_code == 422


def test_order_detail_uses_single_join_query_and_blocks_cross_user_access(
    client: TestClient,
    test_engine: Engine,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 2), ("D_TEST_2", 1)])

    selects: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        if statement.strip().upper().startswith("SELECT"):
            selects.append(statement)

    event.listen(test_engine, "before_cursor_execute", record_sql)
    try:
        res = client.get(f"/api/orders/{order['id']}", headers=auth_user["headers"])
    finally:
        event.remove(test_engine, "before_cursor_execute", record_sql)

    assert res.status_code == 200
    assert len(selects) == 2
    assert "JOIN" in selects[1].upper()
    assert len(res.json()["items"]) == 2

    # Cross-user and nonexistent order access denied with 404
    assert client.get(f"/api/orders/{order['id']}", headers=second_user["headers"]).status_code == 404
    assert client.get("/api/orders/99999", headers=auth_user["headers"]).status_code == 404
    assert client.get("/api/orders/0", headers=auth_user["headers"]).status_code == 404


def test_unauthenticated_order_endpoints_rejected(client: TestClient, seeded_catalog: dict):
    assert client.post("/api/orders/checkout").status_code == 401
    assert client.get("/api/orders/").status_code == 401
    assert client.get("/api/orders/1").status_code == 401
    assert client.patch("/api/orders/1/cancel").status_code == 401


def test_customer_cancel_pending_order_preserves_records(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 2)])

    # Other user cannot cancel
    assert client.patch(f"/api/orders/{order['id']}/cancel", headers=second_user["headers"]).status_code == 404
    assert client.patch("/api/orders/99999/cancel", headers=auth_user["headers"]).status_code == 404

    # Owner cancels pending order
    res = client.patch(f"/api/orders/{order['id']}/cancel", headers=auth_user["headers"])
    assert res.status_code == 200
    assert res.json()["status"] == "cancelled"
    assert len(res.json()["items"]) == 1

    # DB rows retained
    assert db_session.query(Order).filter(Order.id == order["id"]).first().status == OrderStatus.CANCELLED
    assert db_session.query(OrderItem).filter(OrderItem.order_id == order["id"]).count() == 1

    # Repeat cancel rejected
    assert client.patch(f"/api/orders/{order['id']}/cancel", headers=auth_user["headers"]).status_code == 409


@pytest.mark.parametrize(
    "status_steps",
    [
        [OrderStatus.CONFIRMED],
        [OrderStatus.CONFIRMED, OrderStatus.PREPARING],
        [OrderStatus.CONFIRMED, OrderStatus.PREPARING, OrderStatus.OUT_FOR_DELIVERY],
        [
            OrderStatus.CONFIRMED,
            OrderStatus.PREPARING,
            OrderStatus.OUT_FOR_DELIVERY,
            OrderStatus.DELIVERED,
        ],
    ],
)
def test_customer_cannot_cancel_non_pending_order(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
    status_steps: list[OrderStatus],
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 1)])
    for step in status_steps:
        update_order_status(db_session, order["id"], step)

    res = client.patch(f"/api/orders/{order['id']}/cancel", headers=auth_user["headers"])
    assert res.status_code == 409


def test_cancel_rollback_on_db_error(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 1)])
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()

    original_commit = db_session.commit

    def fail_commit():
        raise OperationalError("COMMIT", {}, Exception("simulated db error"))

    db_session.commit = fail_commit
    try:
        with pytest.raises(HTTPException) as exc_info:
            cancel_user_order(db_session, user, order["id"])
        assert exc_info.value.status_code == 500
    finally:
        db_session.commit = original_commit

    assert db_session.query(Order).filter(Order.id == order["id"]).first().status == OrderStatus.PENDING


@pytest.mark.parametrize(
    "path_statuses",
    [
        [OrderStatus.CONFIRMED, OrderStatus.PREPARING, OrderStatus.OUT_FOR_DELIVERY, OrderStatus.DELIVERED],
        [OrderStatus.CANCELLED],
        [OrderStatus.CONFIRMED, OrderStatus.CANCELLED],
    ],
)
def test_valid_operational_status_transitions(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
    path_statuses: list[OrderStatus],
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 1)])
    for target in path_statuses:
        updated = update_order_status(db_session, order["id"], target)
        assert updated.status == target


@pytest.mark.parametrize(
    "src,dst",
    [
        (src, dst)
        for src in OrderStatus
        for dst in OrderStatus
        if dst not in ALLOWED_STATUS_TRANSITIONS[src]
    ],
)
def test_invalid_operational_status_transitions_rejected(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
    place_order,
    src: OrderStatus,
    dst: OrderStatus,
):
    order = place_order(auth_user["headers"], [("D_TEST_1", 1)])
    db_session.query(Order).filter(Order.id == order["id"]).update({Order.status: src})
    db_session.commit()

    with pytest.raises(HTTPException) as exc_info:
        update_order_status(db_session, order["id"], dst)

    assert exc_info.value.status_code == 409
    assert db_session.query(Order).filter(Order.id == order["id"]).first().status == src


def test_operational_status_update_nonexistent_order_and_route_exposure(db_session: Session):
    with pytest.raises(HTTPException) as exc_info:
        update_order_status(db_session, 99999, OrderStatus.CONFIRMED)
    assert exc_info.value.status_code == 404

    order_paths = {
        path: sorted(methods.keys())
        for path, methods in app.openapi()["paths"].items()
        if path.startswith("/api/orders")
    }
    assert order_paths == {
        "/api/orders/checkout": ["post"],
        "/api/orders/": ["get"],
        "/api/orders/{order_id}": ["get"],
        "/api/orders/{order_id}/cancel": ["patch"],
    }
