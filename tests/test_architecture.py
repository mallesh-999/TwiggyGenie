import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.dependencies import CurrentUser, DBSession
from app.main import app
from app.models.cart import CartItem
from app.models.user import User
from app.routes.cart import remove_from_cart, update_cart_quantity
from app.routes.evaluation import create_user_token
from app.schemas.user import UserProfile


def test_openapi_schema_contract():
    schema = app.openapi()
    paths = {
        path: sorted(methods.keys())
        for path, methods in schema["paths"].items()
    }
    assert paths == {
        "/": ["get"],
        "/demo": ["get"],
        "/api/auth/me": ["get"],
        "/api/eval/token": ["post"],
        "/api/restaurants/": ["get"],
        "/api/restaurants/{restaurant_id}/menu": ["get"],
        "/api/dishes/search": ["get"],
        "/api/cart/": ["get"],
        "/api/cart/items": ["post"],
        "/api/cart/items/{dish_id}": ["delete", "put"],
        "/api/orders/checkout": ["post"],
        "/api/orders/": ["get"],
        "/api/orders/{order_id}": ["get"],
        "/api/orders/{order_id}/cancel": ["patch"],
        "/api/chat": ["post"],
        "/api/chat/confirm": ["post"],
        "/api/chat/cancel-confirm": ["post"],
    }
    assert DBSession is not None
    assert CurrentUser is not None


def test_cart_update_and_remove_rollback_on_db_error(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()
    item = CartItem(
        user_id=user.id,
        restaurant_id="R_TEST_1",
        dish_id="D_TEST_1",
        quantity=2,
    )
    db_session.add(item)
    db_session.commit()

    original_commit = db_session.commit

    def fail_commit():
        raise OperationalError("COMMIT", {}, Exception("sensitive sql error"))

    db_session.commit = fail_commit
    try:
        with pytest.raises(HTTPException) as upd_exc:
            update_cart_quantity("D_TEST_1", 5, db_session, user)
        assert upd_exc.value.status_code == 500
        assert "sensitive sql" not in upd_exc.value.detail.lower()

        with pytest.raises(HTTPException) as del_exc:
            remove_from_cart("D_TEST_1", db_session, user)
        assert del_exc.value.status_code == 500
        assert "sensitive sql" not in del_exc.value.detail.lower()
    finally:
        db_session.commit = original_commit

    persisted = db_session.query(CartItem).filter(CartItem.user_id == user.id).first()
    assert persisted is not None
    assert persisted.quantity == 2


def test_create_user_token_rollback_on_db_error(
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
):
    original_commit = db_session.commit

    def fail_commit():
        raise OperationalError("COMMIT", {}, Exception("sensitive sql error"))

    db_session.commit = fail_commit
    try:
        with caplog.at_level("ERROR", logger="app.routes.evaluation"):
            with pytest.raises(HTTPException) as exc_info:
                create_user_token(
                    profile=UserProfile(city="Bengaluru", diet="veg", allergens=[], budget=500),
                    db=db_session,
                )
    finally:
        db_session.commit = original_commit

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to create user token due to a database error"
    assert "sensitive sql" not in exc_info.value.detail.lower()
    assert db_session.query(User).count() == 0
    assert any(
        rec.name == "app.routes.evaluation"
        and "Database error while creating user token" in rec.message
        and rec.exc_info is not None
        for rec in caplog.records
    )
