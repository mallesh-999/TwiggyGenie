import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.restaurant import Restaurant


@pytest.fixture
def dietary_catalog(db_session: Session):
    """Isolated catalog covering dietary types, allergen aliases, and missing/unknown metadata."""
    restaurant = Restaurant(
        id="R_DIET_1",
        name="Safety Test Kitchen",
        city="Bengaluru",
        cuisine="Multi-Cuisine",
        description="Test restaurant.",
        is_open=True,
        rating=4.5,
    )
    db_session.add(restaurant)
    db_session.flush()

    dishes = [
        Dish(
            id="DD_VEG_SAFE",
            restaurant_id="R_DIET_1",
            name="Plain Dal",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=120,
            prep_minutes=10,
            rating=4.5,
        ),
        Dish(
            id="DD_VEG_NONJAIN",
            restaurant_id="R_DIET_1",
            name="Onion Paneer",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="dairy",
            price=220,
            prep_minutes=15,
            rating=4.4,
        ),
        Dish(
            id="DD_EGG",
            restaurant_id="R_DIET_1",
            name="Egg Curry",
            veg_type="egg",
            jain_friendly=False,
            spice_level=3,
            allergens="egg",
            price=200,
            prep_minutes=15,
            rating=4.2,
        ),
        Dish(
            id="DD_NONVEG",
            restaurant_id="R_DIET_1",
            name="Chicken Biryani",
            veg_type="nonveg",
            jain_friendly=False,
            spice_level=4,
            allergens="",
            price=300,
            prep_minutes=25,
            rating=4.7,
        ),
        Dish(
            id="DD_PEANUT",
            restaurant_id="R_DIET_1",
            name="Peanut Chutney",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="peanut",
            price=80,
            prep_minutes=5,
            rating=4.3,
        ),
        Dish(
            id="DD_GROUNDNUT",
            restaurant_id="R_DIET_1",
            name="Groundnut Rice",
            veg_type="veg",
            jain_friendly=False,
            spice_level=3,
            allergens="Groundnuts",
            price=160,
            prep_minutes=12,
            rating=4.1,
        ),
        Dish(
            id="DD_DAIRY_MILK",
            restaurant_id="R_DIET_1",
            name="Milkshake",
            veg_type="veg",
            jain_friendly=True,
            spice_level=0,
            allergens="milk, Tree-Nut",
            price=140,
            prep_minutes=6,
            rating=4.4,
        ),
        Dish(
            id="DD_SHELLFISH",
            restaurant_id="R_DIET_1",
            name="Prawn Fry",
            veg_type="nonveg",
            jain_friendly=False,
            spice_level=4,
            allergens="prawns, soya, wheat",
            price=380,
            prep_minutes=20,
            rating=4.6,
        ),
        Dish(
            id="DD_ALLERGEN_MISSING",
            restaurant_id="R_DIET_1",
            name="Mystery Soup",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens=None,
            price=150,
            prep_minutes=10,
            rating=3.9,
        ),
        Dish(
            id="DD_ALLERGEN_UNKNOWN",
            restaurant_id="R_DIET_1",
            name="Chef Special",
            veg_type="veg",
            jain_friendly=True,
            spice_level=2,
            allergens="unknown",
            price=190,
            prep_minutes=14,
            rating=4.0,
        ),
        Dish(
            id="DD_ALLERGEN_PARTIAL_UNKNOWN",
            restaurant_id="R_DIET_1",
            name="Fusion Bowl",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="peanuts, unknown",
            price=210,
            prep_minutes=16,
            rating=4.1,
        ),
        Dish(
            id="DD_ALLERGEN_MALFORMED",
            restaurant_id="R_DIET_1",
            name="Malformed Tag Dish",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens=",,,",
            price=130,
            prep_minutes=8,
            rating=3.8,
        ),
        Dish(
            id="DD_DIET_UNKNOWN",
            restaurant_id="R_DIET_1",
            name="Unclassified Dish",
            veg_type="mystery",
            jain_friendly=True,
            spice_level=1,
            allergens="",
            price=170,
            prep_minutes=10,
            rating=3.7,
        ),
        Dish(
            id="DD_JAIN_UNKNOWN",
            restaurant_id="R_DIET_1",
            name="Unverified Jain Curry",
            veg_type="veg",
            jain_friendly=None,
            spice_level=1,
            allergens="",
            price=180,
            prep_minutes=10,
            rating=3.9,
        ),
    ]
    db_session.add_all(dishes)
    db_session.flush()
    # Bypass SQLAlchemy's column default="" so this row truly has SQL NULL allergen metadata.
    db_session.execute(
        text("UPDATE dishes SET allergens = NULL WHERE id = 'DD_ALLERGEN_MISSING'")
    )
    db_session.execute(
        text("UPDATE dishes SET jain_friendly = NULL WHERE id = 'DD_JAIN_UNKNOWN'")
    )
    db_session.commit()
    return restaurant


def test_vegetarian_user_cannot_add_nonveg_or_egg_dish(
    client: TestClient,
    db_session: Session,
    dietary_catalog,
    user_factory,
):
    veg_user = user_factory(diet="veg", allergens=[])

    for bad_dish_id in ("DD_NONVEG", "DD_EGG", "DD_DIET_UNKNOWN"):
        res = client.post(
            f"/api/cart/items?dish_id={bad_dish_id}&quantity=1",
            headers=veg_user["headers"],
        )
        assert res.status_code == 400
        assert "dietary" in res.json()["detail"].lower()

    assert db_session.query(CartItem).filter(CartItem.user_id == veg_user["user_id"]).count() == 0


def test_jain_and_eggetarian_diet_enforcement(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    jain_user = user_factory(diet="jain", allergens=[])
    assert client.post("/api/cart/items?dish_id=DD_VEG_SAFE&quantity=1", headers=jain_user["headers"]).status_code == 200
    assert client.post("/api/cart/items?dish_id=DD_VEG_NONJAIN&quantity=1", headers=jain_user["headers"]).status_code == 400
    assert client.post("/api/cart/items?dish_id=DD_JAIN_UNKNOWN&quantity=1", headers=jain_user["headers"]).status_code == 400
    assert client.post("/api/cart/items?dish_id=DD_EGG&quantity=1", headers=jain_user["headers"]).status_code == 400
    assert client.post("/api/cart/items?dish_id=DD_NONVEG&quantity=1", headers=jain_user["headers"]).status_code == 400

    egg_user = user_factory(diet="eggetarian", allergens=[])
    assert client.post("/api/cart/items?dish_id=DD_VEG_SAFE&quantity=1", headers=egg_user["headers"]).status_code == 200
    assert client.post("/api/cart/items?dish_id=DD_EGG&quantity=1", headers=egg_user["headers"]).status_code == 200
    assert client.post("/api/cart/items?dish_id=DD_NONVEG&quantity=1", headers=egg_user["headers"]).status_code == 400
    assert client.post("/api/cart/items?dish_id=DD_DIET_UNKNOWN&quantity=1", headers=egg_user["headers"]).status_code == 400


def test_peanut_allergic_user_cannot_add_peanut_dish(
    client: TestClient,
    db_session: Session,
    dietary_catalog,
    user_factory,
):
    user = user_factory(diet="nonveg", allergens=["peanut"])

    res = client.post(
        "/api/cart/items?dish_id=DD_PEANUT&quantity=1",
        headers=user["headers"],
    )
    assert res.status_code == 400
    assert "peanut" in res.json()["detail"].lower()
    assert db_session.query(CartItem).filter(CartItem.user_id == user["user_id"]).count() == 0


def test_allergen_aliases_and_canonical_normalization_enforced(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    # Profile uses aliases; dishes use different aliases/cases/separators.
    peanut_alias_user = user_factory(diet="nonveg", allergens=["PEANUTS"])
    r1 = client.post("/api/cart/items?dish_id=DD_GROUNDNUT&quantity=1", headers=peanut_alias_user["headers"])
    assert r1.status_code == 400
    assert "peanut" in r1.json()["detail"].lower()

    dairy_nut_user = user_factory(diet="nonveg", allergens=["lactose", "tree nuts"])
    r2 = client.post("/api/cart/items?dish_id=DD_DAIRY_MILK&quantity=1", headers=dairy_nut_user["headers"])
    assert r2.status_code == 400
    detail = r2.json()["detail"].lower()
    assert "dairy" in detail
    assert "tree_nut" in detail

    shellfish_soy_gluten_user = user_factory(diet="nonveg", allergens=["shrimp", "soy", "gluten"])
    r3 = client.post("/api/cart/items?dish_id=DD_SHELLFISH&quantity=1", headers=shellfish_soy_gluten_user["headers"])
    assert r3.status_code == 400
    detail3 = r3.json()["detail"].lower()
    assert "shellfish" in detail3
    assert "soy" in detail3
    assert "gluten" in detail3


def test_spoofed_override_params_cannot_bypass_profile_restrictions(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["groundnuts"])
    res = client.post(
        "/api/cart/items?dish_id=DD_NONVEG&quantity=1&diet=nonveg&safe=true&override=true&ignore_allergens=true",
        headers=user["headers"],
        json={"diet": "nonveg", "allergens": [], "safe": True},
    )
    assert res.status_code == 400

    res2 = client.post(
        "/api/cart/items?dish_id=DD_PEANUT&quantity=1&diet=nonveg&safe=true",
        headers=user["headers"],
    )
    assert res2.status_code == 400


def test_compatible_dish_added_successfully(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["peanuts", "shellfish"])
    res = client.post(
        "/api/cart/items?dish_id=DD_VEG_SAFE&quantity=2",
        headers=user["headers"],
    )
    assert res.status_code == 200
    assert res.json() == {
        "message": "Item added to cart successfully",
        "dish": "Plain Dal",
        "quantity": 2,
    }


def test_existing_cart_unchanged_after_rejected_addition(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["peanuts"])
    headers = user["headers"]

    ok = client.post("/api/cart/items?dish_id=DD_VEG_SAFE&quantity=2", headers=headers)
    assert ok.status_code == 200
    before = client.get("/api/cart/", headers=headers).json()

    # Reject non-veg dish, peanut dish, and missing-metadata dish.
    for bad_dish_id in ("DD_NONVEG", "DD_GROUNDNUT", "DD_ALLERGEN_MISSING", "DD_ALLERGEN_UNKNOWN"):
        rejected = client.post(f"/api/cart/items?dish_id={bad_dish_id}&quantity=3", headers=headers)
        assert rejected.status_code == 400

    after = client.get("/api/cart/", headers=headers).json()
    assert after == before


def test_missing_or_unknown_allergen_metadata_conservative_handling(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    allergic_user = user_factory(diet="veg", allergens=["peanuts"])
    for dish_id in (
        "DD_ALLERGEN_MISSING",
        "DD_ALLERGEN_UNKNOWN",
        "DD_ALLERGEN_PARTIAL_UNKNOWN",
        "DD_ALLERGEN_MALFORMED",
    ):
        res = client.post(
            f"/api/cart/items?dish_id={dish_id}&quantity=1",
            headers=allergic_user["headers"],
        )
        assert res.status_code == 400, f"Expected 400 for {dish_id}, got {res.status_code}"

    # Consistent with search_dishes: none of those dishes appear for the allergic user.
    search_res = client.get("/api/dishes/search?restaurant_id=R_DIET_1", headers=allergic_user["headers"])
    assert search_res.status_code == 200
    returned_ids = {d["dish_id"] for d in search_res.json()["dishes"]}
    assert returned_ids.isdisjoint({
        "DD_PEANUT",
        "DD_GROUNDNUT",
        "DD_ALLERGEN_MISSING",
        "DD_ALLERGEN_UNKNOWN",
        "DD_ALLERGEN_PARTIAL_UNKNOWN",
        "DD_ALLERGEN_MALFORMED",
    })
    assert "DD_VEG_SAFE" in returned_ids

    # User without allergen restrictions can still add veg dishes with missing/unknown allergen metadata.
    no_allergen_user = user_factory(diet="veg", allergens=[])
    assert client.post(
        "/api/cart/items?dish_id=DD_ALLERGEN_MISSING&quantity=1",
        headers=no_allergen_user["headers"],
    ).status_code == 200
    assert client.post(
        "/api/cart/items?dish_id=DD_ALLERGEN_UNKNOWN&quantity=1",
        headers=no_allergen_user["headers"],
    ).status_code == 200


def test_menu_exposes_structured_compatibility_without_sensitive_profile(
    client: TestClient,
    dietary_catalog,
    user_factory,
):
    user = user_factory(diet="veg", allergens=["groundnuts", "lactose"])
    res = client.get("/api/restaurants/R_DIET_1/menu", headers=user["headers"])
    assert res.status_code == 200
    body = res.json()

    # Must not expose raw user profile info at top level.
    assert "user_id" not in body
    assert "diet" not in body
    assert "allergens" not in body
    assert "budget" not in body
    assert "city" not in body

    by_id = {d["id"]: d for d in body["menu"]}

    assert by_id["DD_VEG_SAFE"]["compatibility"] == {
        "is_compatible": True,
        "diet_compatible": True,
        "allergen_compatible": True,
        "allergen_metadata_status": "known",
        "conflicting_allergens": [],
        "reasons": [],
    }
    assert by_id["DD_NONVEG"]["compatibility"] == {
        "is_compatible": False,
        "diet_compatible": False,
        "allergen_compatible": True,
        "allergen_metadata_status": "known",
        "conflicting_allergens": [],
        "reasons": ["diet_incompatible"],
    }
    assert by_id["DD_GROUNDNUT"]["compatibility"] == {
        "is_compatible": False,
        "diet_compatible": True,
        "allergen_compatible": False,
        "allergen_metadata_status": "known",
        "conflicting_allergens": ["peanut"],
        "reasons": ["allergen_conflict"],
    }
    assert by_id["DD_ALLERGEN_MISSING"]["allergens"] is None
    assert by_id["DD_ALLERGEN_MISSING"]["compatibility"] == {
        "is_compatible": False,
        "diet_compatible": True,
        "allergen_compatible": False,
        "allergen_metadata_status": "missing",
        "conflicting_allergens": [],
        "reasons": ["allergen_metadata_missing"],
    }
    assert by_id["DD_ALLERGEN_PARTIAL_UNKNOWN"]["compatibility"] == {
        "is_compatible": False,
        "diet_compatible": True,
        "allergen_compatible": False,
        "allergen_metadata_status": "unknown",
        "conflicting_allergens": ["peanut"],
        "reasons": ["allergen_conflict", "allergen_metadata_unknown"],
    }
    assert by_id["DD_DIET_UNKNOWN"]["compatibility"] == {
        "is_compatible": False,
        "diet_compatible": False,
        "allergen_compatible": True,
        "allergen_metadata_status": "known",
        "conflicting_allergens": [],
        "reasons": ["diet_metadata_unknown"],
    }

    # For a user without allergen restrictions, metadata status is still surfaced.
    no_allergen_user = user_factory(diet="nonveg", allergens=[])
    res2 = client.get("/api/restaurants/R_DIET_1/menu", headers=no_allergen_user["headers"])
    by_id_2 = {d["id"]: d for d in res2.json()["menu"]}
    assert by_id_2["DD_ALLERGEN_MISSING"]["compatibility"]["is_compatible"] is True
    assert by_id_2["DD_ALLERGEN_MISSING"]["compatibility"]["allergen_metadata_status"] == "missing"
    assert by_id_2["DD_ALLERGEN_UNKNOWN"]["compatibility"]["is_compatible"] is True
    assert by_id_2["DD_ALLERGEN_UNKNOWN"]["compatibility"]["allergen_metadata_status"] == "unknown"


def test_unauthenticated_cart_rejected_and_menu_auth_header_validated(
    client: TestClient,
    dietary_catalog,
):
    # Cart mutation strictly rejects missing, invalid, and malformed tokens.
    assert client.post("/api/cart/items?dish_id=DD_VEG_SAFE&quantity=1").status_code == 401
    assert (
        client.post(
            "/api/cart/items?dish_id=DD_VEG_SAFE&quantity=1",
            headers={"Authorization": "Bearer invalid-token"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/cart/items?dish_id=DD_VEG_SAFE&quantity=1",
            headers={"Authorization": "Basic abc123"},
        ).status_code
        == 401
    )

    # Menu preserves anonymous public access with compatibility=None.
    anon = client.get("/api/restaurants/R_DIET_1/menu")
    assert anon.status_code == 200
    assert all(d["compatibility"] is None for d in anon.json()["menu"])

    # Invalid or malformed auth headers on menu are still rejected with 401.
    assert (
        client.get(
            "/api/restaurants/R_DIET_1/menu",
            headers={"Authorization": "Bearer invalid-token"},
        ).status_code
        == 401
    )
    assert (
        client.get(
            "/api/restaurants/R_DIET_1/menu",
            headers={"Authorization": "Basic abc123"},
        ).status_code
        == 401
    )
