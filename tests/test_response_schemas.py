from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.schemas.cart import (
    CartAddResponse,
    CartItemResponse,
    CartRemoveResponse,
    CartResponse,
    CartUpdateResponse,
)
from app.schemas.restaurant import (
    DishResponse,
    RestaurantMenuResponse,
    RestaurantResponse,
)


def test_restaurant_list_response_schema_and_exact_fields(
    client: TestClient,
    seeded_catalog: dict,
):
    response = client.get("/api/restaurants/")
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 4

    expected_keys = {
        "id",
        "name",
        "city",
        "cuisine",
        "description",
        "lat",
        "lng",
        "rating",
        "open_hours",
        "is_open",
        "price_band",
    }
    for item in items:
        assert set(item.keys()) == expected_keys
        parsed = RestaurantResponse.model_validate(item)
        assert parsed.id == item["id"]


def test_restaurant_menu_response_schema_and_exact_fields(
    client: TestClient,
    seeded_catalog: dict,
):
    response = client.get("/api/restaurants/R_TEST_1/menu")
    assert response.status_code == 200
    body = response.json()

    assert set(body.keys()) == {
        "restaurant_id",
        "restaurant_name",
        "total_dishes",
        "menu",
    }
    expected_dish_keys = {
        "id",
        "restaurant_id",
        "name",
        "veg_type",
        "jain_friendly",
        "spice_level",
        "allergens",
        "price",
        "prep_minutes",
        "rating",
        "compatibility",
    }
    for dish in body["menu"]:
        assert set(dish.keys()) == expected_dish_keys
        assert dish["compatibility"] is None

    parsed = RestaurantMenuResponse.model_validate(body)
    assert parsed.total_dishes == len(parsed.menu) == 3


def test_restaurant_menu_authenticated_compatibility_schema(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    response = client.get("/api/restaurants/R_TEST_1/menu", headers=auth_user["headers"])
    assert response.status_code == 200
    body = response.json()
    expected_compat_keys = {
        "is_compatible",
        "diet_compatible",
        "allergen_compatible",
        "allergen_metadata_status",
        "conflicting_allergens",
        "reasons",
    }
    for dish in body["menu"]:
        assert dish["compatibility"] is not None
        assert set(dish["compatibility"].keys()) == expected_compat_keys

    RestaurantMenuResponse.model_validate(body)


def test_cart_endpoints_response_schema_compatibility(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    headers = auth_user["headers"]

    add_res = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=2", headers=headers)
    assert add_res.status_code == 200
    add_body = add_res.json()
    assert set(add_body.keys()) == {"message", "dish", "quantity"}
    assert CartAddResponse.model_validate(add_body).quantity == 2

    view_res = client.get("/api/cart/", headers=headers)
    assert view_res.status_code == 200
    view_body = view_res.json()
    assert set(view_body.keys()) == {"user_id", "restaurant_id", "items", "total_items", "total_price"}
    assert view_body["restaurant_id"] == "R_TEST_1"
    assert set(view_body["items"][0].keys()) == {
        "dish_id",
        "dish_name",
        "quantity",
        "unit_price",
        "subtotal",
    }
    parsed_cart = CartResponse.model_validate(view_body)
    assert parsed_cart.total_price == 360

    upd_res = client.put("/api/cart/items/D_TEST_1?quantity=3", headers=headers)
    assert upd_res.status_code == 200
    upd_body = upd_res.json()
    assert set(upd_body.keys()) == {"message", "dish_id", "quantity"}
    assert CartUpdateResponse.model_validate(upd_body).quantity == 3

    del_res = client.delete("/api/cart/items/D_TEST_1", headers=headers)
    assert del_res.status_code == 200
    del_body = del_res.json()
    assert set(del_body.keys()) == {"message", "dish_id"}
    assert CartRemoveResponse.model_validate(del_body).dish_id == "D_TEST_1"


def test_extra_internal_orm_attributes_not_exposed():
    fake_restaurant = SimpleNamespace(
        id="R_X",
        name="Name",
        city="City",
        cuisine="Cuisine",
        description=None,
        lat=None,
        lng=None,
        rating=None,
        open_hours=None,
        is_open=True,
        price_band=2,
        internal_secret="do-not-expose",
    )
    dumped = RestaurantResponse.model_validate(fake_restaurant).model_dump()
    assert "internal_secret" not in dumped


def test_invalid_orm_data_rejected_by_schemas():
    with pytest.raises(ValidationError):
        DishResponse.model_validate(
            SimpleNamespace(
                id="D_BAD",
                restaurant_id="R_X",
                name="Bad Price",
                veg_type="veg",
                jain_friendly=False,
                spice_level=1,
                allergens="",
                price=-50,
                prep_minutes=10,
                rating=4.0,
            )
        )

    with pytest.raises(ValidationError):
        CartItemResponse(
            dish_id="D_1",
            dish_name="Item",
            quantity=0,
            unit_price=100,
            subtotal=0,
        )

    with pytest.raises(ValidationError):
        RestaurantResponse.model_validate(SimpleNamespace(id="R_ONLY_ID"))


def test_openapi_declares_explicit_restaurant_and_cart_schemas():
    oa = app.openapi()
    schema_names = set(oa["components"]["schemas"].keys())
    expected_schemas = {
        "RestaurantResponse",
        "DishResponse",
        "RestaurantMenuResponse",
        "CartItemResponse",
        "CartResponse",
        "CartAddResponse",
        "CartUpdateResponse",
        "CartRemoveResponse",
    }
    assert expected_schemas.issubset(schema_names)

    def _ref(path: str, method: str) -> str:
        schema = oa["paths"][path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        if schema.get("type") == "array":
            return schema["items"]["$ref"]
        return schema["$ref"]

    assert _ref("/api/restaurants/", "get") == "#/components/schemas/RestaurantResponse"
    assert _ref("/api/restaurants/{restaurant_id}/menu", "get") == "#/components/schemas/RestaurantMenuResponse"
    assert _ref("/api/cart/", "get") == "#/components/schemas/CartResponse"
    assert _ref("/api/cart/items", "post") == "#/components/schemas/CartAddResponse"
    assert _ref("/api/cart/items/{dish_id}", "put") == "#/components/schemas/CartUpdateResponse"
    assert _ref("/api/cart/items/{dish_id}", "delete") == "#/components/schemas/CartRemoveResponse"
