import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.models.restaurant import Restaurant


def test_view_empty_cart(client: TestClient, auth_user: dict):
    response = client.get("/api/cart/", headers=auth_user["headers"])

    assert response.status_code == 200
    assert response.json() == {
        "user_id": auth_user["user_id"],
        "restaurant_id": None,
        "items": [],
        "total_items": 0,
        "total_price": 0,
    }


def test_add_view_update_remove_cart_flow(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]

    # Add dish
    add_res = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=2", headers=headers)
    assert add_res.status_code == 200
    assert add_res.json()["quantity"] == 2
    assert add_res.json()["dish"] == "Masala Dosa"

    # Adding same dish increments quantity
    add_again = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers)
    assert add_again.status_code == 200
    assert add_again.json()["quantity"] == 3

    # Add second dish and inspect totals
    client.post("/api/cart/items?dish_id=D_TEST_2&quantity=2", headers=headers)
    view_res = client.get("/api/cart/", headers=headers)
    assert view_res.status_code == 200
    cart = view_res.json()
    assert cart["total_items"] == 2
    assert cart["total_price"] == (180 * 3) + (90 * 2)

    by_dish = {i["dish_id"]: i for i in cart["items"]}
    assert by_dish["D_TEST_1"]["subtotal"] == 540
    assert by_dish["D_TEST_2"]["subtotal"] == 180

    # Update quantity
    upd_res = client.put("/api/cart/items/D_TEST_1?quantity=1", headers=headers)
    assert upd_res.status_code == 200
    assert upd_res.json() == {
        "message": "Cart quantity updated successfully",
        "dish_id": "D_TEST_1",
        "quantity": 1,
    }
    assert client.get("/api/cart/", headers=headers).json()["total_price"] == 180 + 180

    # Remove dish
    del_res = client.delete("/api/cart/items/D_TEST_1", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json() == {
        "message": "Item removed from cart successfully",
        "dish_id": "D_TEST_1",
    }

    after = client.get("/api/cart/", headers=headers).json()
    assert after["total_items"] == 1
    assert after["total_price"] == 180


@pytest.mark.parametrize("bad_quantity", [0, -1, -10, 101, 10**18])
def test_invalid_quantity_rejected_on_add_and_update(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    bad_quantity: int,
):
    headers = auth_user["headers"]
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers).status_code == 200

    add_res = client.post(
        f"/api/cart/items?dish_id=D_TEST_2&quantity={bad_quantity}",
        headers=headers,
    )
    upd_res = client.put(
        f"/api/cart/items/D_TEST_1?quantity={bad_quantity}",
        headers=headers,
    )

    assert add_res.status_code == 422
    assert upd_res.status_code == 422

    # Invalid quantities must not mutate the existing cart.
    cart = client.get("/api/cart/", headers=headers).json()
    assert cart["total_items"] == 1
    assert cart["items"][0]["dish_id"] == "D_TEST_1"
    assert cart["items"][0]["quantity"] == 1


def test_cart_quantity_boundaries_1_and_100_accepted(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers).status_code == 200
    assert client.put("/api/cart/items/D_TEST_1?quantity=100", headers=headers).status_code == 200
    assert client.get("/api/cart/", headers=headers).json()["items"][0]["quantity"] == 100

    # Incrementing past 100 via POST is also rejected without mutating the cart.
    overflow = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers)
    assert overflow.status_code == 400
    assert client.get("/api/cart/", headers=headers).json()["items"][0]["quantity"] == 100

    # Reset and confirm adding 100 directly succeeds.
    assert client.delete("/api/cart/items/D_TEST_1", headers=headers).status_code == 200
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=100", headers=headers).status_code == 200
    assert client.get("/api/cart/", headers=headers).json()["items"][0]["quantity"] == 100


def test_nonexistent_dish_and_missing_cart_item(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]

    add_res = client.post("/api/cart/items?dish_id=D_MISSING&quantity=1", headers=headers)
    upd_res = client.put("/api/cart/items/D_TEST_1?quantity=2", headers=headers)
    del_res = client.delete("/api/cart/items/D_TEST_1", headers=headers)

    assert add_res.status_code == 404
    assert add_res.json()["detail"] == "Dish not found"
    assert upd_res.status_code == 404
    assert upd_res.json()["detail"] == "Item not found in cart"
    assert del_res.status_code == 404
    assert del_res.json()["detail"] == "Item not found in cart"


def test_add_dish_from_closed_restaurant_rejected(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    res = client.post(
        "/api/cart/items?dish_id=D_TEST_5&quantity=1",
        headers=auth_user["headers"],
    )

    assert res.status_code == 400
    assert res.json()["detail"] == "Restaurant is currently closed"


def test_unauthenticated_cart_requests_rejected(client: TestClient, seeded_catalog: dict):
    assert client.get("/api/cart/").status_code == 401
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1").status_code == 401
    assert client.put("/api/cart/items/D_TEST_1?quantity=2").status_code == 401
    assert client.delete("/api/cart/items/D_TEST_1").status_code == 401


def test_cart_isolation_between_users(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
):
    client.post(
        "/api/cart/items?dish_id=D_TEST_1&quantity=2",
        headers=auth_user["headers"],
    )

    # Second user sees an empty cart and cannot modify or remove user 1's item
    assert client.get("/api/cart/", headers=second_user["headers"]).json()["items"] == []
    assert (
        client.put(
            "/api/cart/items/D_TEST_1?quantity=5",
            headers=second_user["headers"],
        ).status_code
        == 404
    )
    assert (
        client.delete(
            "/api/cart/items/D_TEST_1",
            headers=second_user["headers"],
        ).status_code
        == 404
    )

    # First user's cart remains unchanged
    u1_cart = client.get("/api/cart/", headers=auth_user["headers"]).json()
    assert u1_cart["total_items"] == 1
    assert u1_cart["items"][0]["quantity"] == 2


def test_add_multiple_dishes_same_restaurant_allowed(
    client: TestClient,
    seeded_catalog: dict,
    second_user: dict,
):
    headers = second_user["headers"]

    r1 = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers)
    r2 = client.post("/api/cart/items?dish_id=D_TEST_2&quantity=2", headers=headers)
    r3 = client.post("/api/cart/items?dish_id=D_TEST_3&quantity=1", headers=headers)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200

    cart = client.get("/api/cart/", headers=headers).json()
    assert cart["total_items"] == 3
    assert [i["dish_id"] for i in cart["items"]] == ["D_TEST_1", "D_TEST_2", "D_TEST_3"]
    assert cart["total_price"] == 180 + (90 * 2) + 220


def test_add_dish_from_different_restaurant_rejected_and_cart_preserved(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
):
    headers = auth_user["headers"]
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=2", headers=headers).status_code == 200

    # Adding a dish from R_TEST_2 while cart holds R_TEST_1 must be rejected.
    rejected = client.post("/api/cart/items?dish_id=D_TEST_4&quantity=1", headers=headers)
    assert rejected.status_code == 400
    assert "different restaurant" in rejected.json()["detail"].lower()

    # Existing cart remains untouched.
    cart = client.get("/api/cart/", headers=headers).json()
    assert cart["total_items"] == 1
    assert cart["total_price"] == 360
    assert cart["items"][0]["dish_id"] == "D_TEST_1"
    assert cart["items"][0]["quantity"] == 2

    # Another user is unaffected and can still add from R_TEST_2.
    other = client.post(
        "/api/cart/items?dish_id=D_TEST_4&quantity=1",
        headers=second_user["headers"],
    )
    assert other.status_code == 200


def test_update_quantity_rejected_when_restaurant_closed_and_preserved(
    client: TestClient,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=2", headers=headers).status_code == 200

    # Restaurant closes after item was added.
    restaurant = db_session.query(Restaurant).filter(Restaurant.id == "R_TEST_1").first()
    restaurant.is_open = False
    db_session.commit()

    res = client.put("/api/cart/items/D_TEST_1?quantity=5", headers=headers)
    assert res.status_code == 400
    assert res.json()["detail"] == "Restaurant is currently closed"

    # Original quantity remains unchanged.
    cart = client.get("/api/cart/", headers=headers).json()
    assert cart["items"][0]["quantity"] == 2
    assert cart["total_price"] == 360


def test_update_quantity_succeeds_for_open_restaurant(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]
    assert client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=headers).status_code == 200

    res = client.put("/api/cart/items/D_TEST_1?quantity=4", headers=headers)
    assert res.status_code == 200
    assert res.json()["quantity"] == 4
    assert client.get("/api/cart/", headers=headers).json()["total_price"] == 720


def test_view_cart_avoids_n_plus_one_queries(
    client: TestClient,
    test_engine: Engine,
    seeded_catalog: dict,
    second_user: dict,
):
    headers = second_user["headers"]
    for dish_id in ("D_TEST_1", "D_TEST_2", "D_TEST_3"):
        assert client.post(f"/api/cart/items?dish_id={dish_id}&quantity=1", headers=headers).status_code == 200

    selects: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        if statement.strip().upper().startswith("SELECT"):
            selects.append(statement)

    event.listen(test_engine, "before_cursor_execute", record_sql)
    try:
        res = client.get("/api/cart/", headers=headers)
    finally:
        event.remove(test_engine, "before_cursor_execute", record_sql)

    assert res.status_code == 200
    body = res.json()
    assert body["total_items"] == 3
    assert body["total_price"] == 180 + 90 + 220
    # 1 SELECT for bearer-token auth + 1 SELECT JOIN for cart_items & dishes.
    assert len(selects) == 2, selects
    assert "JOIN" in selects[1].upper()
