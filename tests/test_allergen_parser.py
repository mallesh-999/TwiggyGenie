import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.order import Order
from app.models.restaurant import Restaurant
from app.models.user import User
from app.services.search import (
    inspect_dish_allergens,
    normalize_allergen,
    normalize_allergens,
    parse_dish_allergens,
)


def test_semicolon_separated_allergens():
    assert parse_dish_allergens("peanut;dairy;gluten") == ["peanut", "dairy", "gluten"]
    assert inspect_dish_allergens("peanut; dairy; shellfish") == (
        ["peanut", "dairy", "shellfish"],
        "known",
    )


def test_mixed_comma_and_semicolon_separators():
    raw = "peanut, dairy; gluten,soy;tree nuts"
    assert parse_dish_allergens(raw) == ["peanut", "dairy", "gluten", "soy", "tree_nut"]
    assert inspect_dish_allergens(raw) == (
        ["peanut", "dairy", "gluten", "soy", "tree_nut"],
        "known",
    )


def test_case_and_whitespace_normalization():
    raw = "  PEANUT  ;  DaIrY ,   Tree   Nut  \t ;  SOYA  "
    assert normalize_allergen("  Tree-Nut  ") == "tree_nut"
    assert normalize_allergen("  GROUNDNUTS ") == "peanut"
    assert parse_dish_allergens(raw) == ["peanut", "dairy", "tree_nut", "soy"]
    assert inspect_dish_allergens(raw) == (
        ["peanut", "dairy", "tree_nut", "soy"],
        "known",
    )


def test_canonical_aliases_deduplicated():
    raw = "peanuts; groundnut, milk, lactose; wheat; prawn; shrimp; eggs; treenuts; soya"
    assert inspect_dish_allergens(raw) == (
        ["peanut", "dairy", "gluten", "shellfish", "egg", "tree_nut", "soy"],
        "known",
    )


def test_empty_metadata_treated_as_known_empty():
    assert parse_dish_allergens("") == []
    assert inspect_dish_allergens("") == ([], "known")
    assert inspect_dish_allergens("   ") == ([], "known")


def test_sql_null_metadata_treated_as_missing():
    assert parse_dish_allergens(None) == []
    assert inspect_dish_allergens(None) == ([], "missing")


@pytest.mark.parametrize(
    "raw,expected_known",
    [
        ("unknown", []),
        ("UNSPECIFIED", []),
        ("unverified", []),
        ("not specified", []),
        ("tbd", []),
        ("N/A", []),
        ("na", []),
        ("n.a.", []),
        ("?", []),
        ("peanut; unknown", ["peanut"]),
        ("dairy, n.a.; gluten", ["dairy", "gluten"]),
    ],
)
def test_unknown_sentinel_tokens(raw: str, expected_known: list[str]):
    assert inspect_dish_allergens(raw) == (expected_known, "unknown")


@pytest.mark.parametrize(
    "raw,expected_known",
    [
        (",,,", []),
        (";;;", []),
        (", ; ,", []),
        ("---", []),
        ("___", []),
        ("...", []),
        ("???", []),
        ("!@#", []),
        ("peanut, ---", ["peanut"]),
        ("peanut; ???", ["peanut"]),
        ("dairy, ...; soy", ["dairy", "soy"]),
        (123, []),
    ],
)
def test_malformed_delimiters_and_values_fail_closed(raw, expected_known: list[str]):
    assert inspect_dish_allergens(raw) == (expected_known, "unknown")


def test_profile_allergen_normalization_matches_dish_parsing():
    assert normalize_allergens(["PEANUTS", "Groundnuts", "  Tree   Nuts  "]) == {
        "peanut",
        "tree_nut",
    }
    assert normalize_allergens(["milk; wheat", "soya, shrimp"]) == {
        "dairy",
        "gluten",
        "soy",
        "shellfish",
    }
    assert normalize_allergens("lactose; prawns, eggs") == {
        "dairy",
        "shellfish",
        "egg",
    }
    assert normalize_allergens(None) == set()
    assert normalize_allergens([]) == set()
    assert normalize_allergens(123) == set()  # type: ignore[arg-type]


@pytest.fixture
def parser_catalog(db_session: Session):
    r = Restaurant(
        id="R_PARSE_1",
        name="Parser Test Kitchen",
        city="Bengaluru",
        cuisine="Multi-Cuisine",
        description="Test restaurant.",
        is_open=True,
        rating=4.5,
    )
    db_session.add(r)
    db_session.flush()

    dishes = [
        Dish(
            id="DP_SAFE",
            restaurant_id="R_PARSE_1",
            name="Safe Rice",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=120,
            prep_minutes=10,
            rating=4.5,
        ),
        Dish(
            id="DP_SEMI_PEANUT",
            restaurant_id="R_PARSE_1",
            name="Chutney Combo",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="Groundnuts; milk",
            price=150,
            prep_minutes=12,
            rating=4.3,
        ),
        Dish(
            id="DP_MIXED_DELIM",
            restaurant_id="R_PARSE_1",
            name="Fusion Noodles",
            veg_type="veg",
            jain_friendly=False,
            spice_level=3,
            allergens="wheat, Soya;  Prawns ",
            price=200,
            prep_minutes=15,
            rating=4.2,
        ),
        Dish(
            id="DP_MALFORMED_ONLY",
            restaurant_id="R_PARSE_1",
            name="Bad Tag Dish",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens=", ; ---",
            price=140,
            prep_minutes=10,
            rating=4.0,
        ),
        Dish(
            id="DP_PARTIAL_MALFORMED",
            restaurant_id="R_PARSE_1",
            name="Partial Bad Tag Dish",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="milk; ???",
            price=160,
            prep_minutes=10,
            rating=4.0,
        ),
        Dish(
            id="DP_NULL",
            restaurant_id="R_PARSE_1",
            name="Null Tag Dish",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=130,
            prep_minutes=10,
            rating=4.0,
        ),
    ]
    db_session.add_all(dishes)
    db_session.flush()
    db_session.execute(text("UPDATE dishes SET allergens = NULL WHERE id = 'DP_NULL'"))
    db_session.commit()
    return r


def test_consistency_across_search_menu_cart_and_checkout(
    client: TestClient,
    db_session: Session,
    parser_catalog,
    user_factory,
):
    # Profile uses mixed separators and aliases.
    allergic_user = user_factory(diet="veg", allergens=["PEANUTS; shrimp"])
    headers = allergic_user["headers"]

    unsafe_ids = {
        "DP_SEMI_PEANUT",
        "DP_MIXED_DELIM",
        "DP_MALFORMED_ONLY",
        "DP_PARTIAL_MALFORMED",
        "DP_NULL",
    }

    # 1. Search excludes every unsafe/malformed/null dish and keeps DP_SAFE.
    search_res = client.get("/api/dishes/search?restaurant_id=R_PARSE_1", headers=headers)
    assert search_res.status_code == 200
    assert {d["dish_id"] for d in search_res.json()["dishes"]} == {"DP_SAFE"}

    # 2. Menu marks DP_SAFE compatible and all unsafe/malformed/null dishes incompatible.
    menu_res = client.get("/api/restaurants/R_PARSE_1/menu", headers=headers)
    assert menu_res.status_code == 200
    menu_by_id = {d["id"]: d["compatibility"] for d in menu_res.json()["menu"]}
    assert menu_by_id["DP_SAFE"]["is_compatible"] is True
    for dish_id in unsafe_ids:
        assert menu_by_id[dish_id]["is_compatible"] is False

    # 3. Cart addition rejects every unsafe/malformed/null dish.
    for dish_id in unsafe_ids:
        add_res = client.post(f"/api/cart/items?dish_id={dish_id}&quantity=1", headers=headers)
        assert add_res.status_code == 400, f"Expected 400 for {dish_id}"

    # 4. Checkout rejects pre-existing unsafe/malformed/null cart rows without creating orders.
    non_allergic = user_factory(diet="veg", allergens=[])
    for dish_id in unsafe_ids:
        assert (
            client.post(
                f"/api/cart/items?dish_id={dish_id}&quantity=1",
                headers=non_allergic["headers"],
            ).status_code
            == 200
        )

    db_user = db_session.query(User).filter(User.id == non_allergic["user_id"]).first()
    db_user.allergens = ["groundnuts", "shellfish"]
    db_session.commit()

    chk_res = client.post("/api/orders/checkout", headers=non_allergic["headers"])
    assert chk_res.status_code == 400
    rejected_ids = {i["dish_id"] for i in chk_res.json()["detail"]["incompatible_items"]}
    assert rejected_ids == unsafe_ids
    assert db_session.query(Order).count() == 0
    assert (
        db_session.query(CartItem)
        .filter(CartItem.user_id == non_allergic["user_id"])
        .count()
        == len(unsafe_ids)
    )
