from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, create_app_engine, get_db
from app.main import app
from app.models.cart import CartItem  # noqa: F401
from app.models.dish import Dish
from app.models.order import Order, OrderItem  # noqa: F401
from app.models.agent_session import AgentSession  # noqa: F401
from app.models.restaurant import Restaurant
from app.models.user import User  # noqa: F401


@pytest.fixture
def test_engine(tmp_path: Path):
    """Create an isolated temporary SQLite engine for each test."""
    db_path = tmp_path / "test_twiggy.db"
    engine = create_app_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session_factory(test_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture
def db_session(db_session_factory: sessionmaker[Session]):
    session = db_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session_factory: sessionmaker[Session]):
    """Provide a FastAPI TestClient wired to the isolated temporary database."""
    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def seeded_catalog(db_session: Session) -> dict[str, Any]:
    """Seed minimal self-contained restaurant and dish records for testing."""
    r_open_1 = Restaurant(
        id="R_TEST_1",
        name="Test South Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh dosas and idlis.",
        lat=12.9716,
        lng=77.5946,
        rating=4.6,
        open_hours="08:00-22:00",
        is_open=True,
        price_band=2,
    )
    r_open_2 = Restaurant(
        id="R_TEST_2",
        name="Test Spice House",
        city="Hyderabad",
        cuisine="North Indian",
        description="Curries and biryanis.",
        lat=17.3850,
        lng=78.4867,
        rating=4.3,
        open_hours="11:00-23:00",
        is_open=True,
        price_band=3,
    )
    r_closed = Restaurant(
        id="R_TEST_3",
        name="Test Closed Bistro",
        city="Bengaluru",
        cuisine="Chinese",
        description="Currently shut.",
        lat=12.9352,
        lng=77.6245,
        rating=4.1,
        open_hours="12:00-21:00",
        is_open=False,
        price_band=2,
    )
    r_empty = Restaurant(
        id="R_TEST_4",
        name="Test Empty Cafe",
        city="Mumbai",
        cuisine="Cafe",
        description="No dishes yet.",
        lat=19.0760,
        lng=72.8777,
        rating=4.0,
        open_hours="09:00-20:00",
        is_open=True,
        price_band=1,
    )

    dishes = [
        Dish(
            id="D_TEST_1",
            restaurant_id="R_TEST_1",
            name="Masala Dosa",
            veg_type="veg",
            jain_friendly=False,
            spice_level=3,
            allergens="",
            price=180,
            prep_minutes=12,
            rating=4.5,
        ),
        Dish(
            id="D_TEST_2",
            restaurant_id="R_TEST_1",
            name="Idli Sambar",
            veg_type="veg",
            jain_friendly=True,
            spice_level=2,
            allergens="",
            price=90,
            prep_minutes=8,
            rating=4.2,
        ),
        Dish(
            id="D_TEST_3",
            restaurant_id="R_TEST_1",
            name="Egg Roast",
            veg_type="egg",
            jain_friendly=False,
            spice_level=4,
            allergens="egg",
            price=220,
            prep_minutes=15,
            rating=4.4,
        ),
        Dish(
            id="D_TEST_4",
            restaurant_id="R_TEST_2",
            name="Paneer Butter Masala",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens="dairy",
            price=260,
            prep_minutes=20,
            rating=4.6,
        ),
        Dish(
            id="D_TEST_5",
            restaurant_id="R_TEST_3",
            name="Veg Hakka Noodles",
            veg_type="veg",
            jain_friendly=False,
            spice_level=3,
            allergens="gluten,soy",
            price=200,
            prep_minutes=18,
            rating=4.0,
        ),
    ]

    db_session.add_all([r_open_1, r_open_2, r_closed, r_empty])
    db_session.flush()
    db_session.add_all(dishes)
    db_session.commit()

    return {
        "open_restaurant": r_open_1,
        "other_open_restaurant": r_open_2,
        "closed_restaurant": r_closed,
        "empty_restaurant": r_empty,
        "r1_dishes": dishes[:3],
        "r2_dish": dishes[3],
        "closed_dish": dishes[4],
    }


@pytest.fixture
def user_factory(client: TestClient) -> Callable[..., dict[str, Any]]:
    """Create isolated users via the real token endpoint."""
    def _create_user(
        city: str = "Bengaluru",
        diet: str = "veg",
        allergens: list[str] | None = None,
        budget: int = 1000,
    ) -> dict[str, Any]:
        payload = {
            "city": city,
            "diet": diet,
            "allergens": allergens if allergens is not None else [],
            "budget": budget,
        }
        response = client.post("/api/eval/token", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        return {
            "user_id": body["user_id"],
            "token": body["token"],
            "headers": {"Authorization": f"Bearer {body['token']}"},
            "profile": body["profile"],
        }

    return _create_user


@pytest.fixture
def auth_user(user_factory: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    return user_factory(city="Bengaluru", diet="veg", allergens=["peanuts"], budget=800)


@pytest.fixture
def second_user(user_factory: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    return user_factory(city="Hyderabad", diet="nonveg", allergens=[], budget=1200)


@pytest.fixture
def place_order(client: TestClient) -> Callable[[dict[str, str], list[tuple[str, int]]], dict[str, Any]]:
    """Add dishes to a user's cart and complete checkout."""
    def _place_order(
        headers: dict[str, str],
        items: list[tuple[str, int]],
    ) -> dict[str, Any]:
        for dish_id, quantity in items:
            res = client.post(
                f"/api/cart/items?dish_id={dish_id}&quantity={quantity}",
                headers=headers,
            )
            assert res.status_code == 200, res.text
        checkout_res = client.post("/api/orders/checkout", headers=headers)
        assert checkout_res.status_code == 201, checkout_res.text
        return checkout_res.json()

    return _place_order
