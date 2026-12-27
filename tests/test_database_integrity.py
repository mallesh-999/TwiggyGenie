from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import enable_sqlite_foreign_keys, engine as app_engine
from app.models.order import Order, OrderItem, OrderStatus


def test_sqlite_foreign_keys_enabled_on_test_engine(test_engine: Engine):
    with test_engine.connect() as conn:
        result = conn.execute(text("PRAGMA foreign_keys")).scalar()
        assert result == 1


def test_sqlite_foreign_keys_enabled_on_app_engine():
    # Read-only PRAGMA check on the application engine (no writes to twiggy.db).
    with app_engine.connect() as conn:
        result = conn.execute(text("PRAGMA foreign_keys")).scalar()
        assert result == 1


def test_enable_sqlite_foreign_keys_noop_for_non_sqlite():
    fake_non_sqlite = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    # Should return immediately without attempting to attach SQLite listeners.
    assert enable_sqlite_foreign_keys(fake_non_sqlite) is None


def test_order_with_nonexistent_user_id_rejected(
    db_session: Session,
    seeded_catalog: dict,
):
    bad_order = Order(
        user_id=999999,
        restaurant_id="R_TEST_1",
        total_price=180,
        status=OrderStatus.PENDING,
    )
    db_session.add(bad_order)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
    assert db_session.query(Order).count() == 0


def test_order_with_nonexistent_restaurant_id_rejected(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    bad_order = Order(
        user_id=auth_user["user_id"],
        restaurant_id="R_DOES_NOT_EXIST",
        total_price=180,
        status=OrderStatus.PENDING,
    )
    db_session.add(bad_order)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
    assert db_session.query(Order).count() == 0


def test_order_item_with_nonexistent_order_id_rejected(
    db_session: Session,
    seeded_catalog: dict,
):
    bad_item = OrderItem(
        order_id=999999,
        dish_id="D_TEST_1",
        dish_name="Masala Dosa",
        unit_price=180,
        quantity=1,
        subtotal=180,
    )
    db_session.add(bad_item)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
    assert db_session.query(OrderItem).count() == 0


def test_order_item_with_nonexistent_dish_id_rejected(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    order = Order(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        total_price=180,
        status=OrderStatus.PENDING,
    )
    db_session.add(order)
    db_session.flush()

    bad_item = OrderItem(
        order_id=order.id,
        dish_id="D_DOES_NOT_EXIST",
        dish_name="Ghost Dish",
        unit_price=180,
        quantity=1,
        subtotal=180,
    )
    db_session.add(bad_item)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
    assert db_session.query(Order).count() == 0
    assert db_session.query(OrderItem).count() == 0


def test_valid_foreign_key_relationships_persist(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    order = Order(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        total_price=360,
        status=OrderStatus.PENDING,
        items=[
            OrderItem(
                dish_id="D_TEST_1",
                dish_name="Masala Dosa",
                unit_price=180,
                quantity=2,
                subtotal=360,
            )
        ],
    )
    db_session.add(order)
    db_session.commit()
    db_session.refresh(order)

    assert order.id is not None
    assert len(order.items) == 1
    assert order.items[0].order_id == order.id
    assert order.items[0].dish_id == "D_TEST_1"


def test_sqlite_on_delete_cascade_removes_order_items(
    test_engine: Engine,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    order = Order(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        total_price=270,
        status=OrderStatus.PENDING,
        items=[
            OrderItem(
                dish_id="D_TEST_1",
                dish_name="Masala Dosa",
                unit_price=180,
                quantity=1,
                subtotal=180,
            ),
            OrderItem(
                dish_id="D_TEST_2",
                dish_name="Idli Sambar",
                unit_price=90,
                quantity=1,
                subtotal=90,
            ),
        ],
    )
    db_session.add(order)
    db_session.commit()
    order_id = order.id

    # Bypass ORM cascade with raw SQL to verify SQLite-level ON DELETE CASCADE.
    with test_engine.begin() as conn:
        item_count_before = conn.execute(
            text("SELECT COUNT(*) FROM order_items WHERE order_id = :oid"),
            {"oid": order_id},
        ).scalar()
        assert item_count_before == 2

        conn.execute(
            text("DELETE FROM orders WHERE id = :oid"),
            {"oid": order_id},
        )

        item_count_after = conn.execute(
            text("SELECT COUNT(*) FROM order_items WHERE order_id = :oid"),
            {"oid": order_id},
        ).scalar()
        assert item_count_after == 0


def test_sqlite_blocks_deleting_referenced_dish(
    test_engine: Engine,
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    order = Order(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        total_price=180,
        status=OrderStatus.PENDING,
        items=[
            OrderItem(
                dish_id="D_TEST_1",
                dish_name="Masala Dosa",
                unit_price=180,
                quantity=1,
                subtotal=180,
            )
        ],
    )
    db_session.add(order)
    db_session.commit()

    # order_items.dish_id has no ON DELETE CASCADE, so deleting the dish must fail.
    with pytest.raises(IntegrityError):
        with test_engine.begin() as conn:
            conn.execute(text("DELETE FROM dishes WHERE id = 'D_TEST_1'"))

    with test_engine.connect() as conn:
        dish_exists = conn.execute(
            text("SELECT COUNT(*) FROM dishes WHERE id = 'D_TEST_1'")
        ).scalar()
        item_exists = conn.execute(
            text("SELECT COUNT(*) FROM order_items WHERE dish_id = 'D_TEST_1'")
        ).scalar()
        assert dish_exists == 1
        assert item_exists == 1


def test_database_url_env_override_and_default_preservation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    from app.database import (
        DATABASE_URL_ENV_VAR,
        DEFAULT_DATABASE_URL,
        create_app_engine,
        resolve_database_url,
    )

    # Unset and whitespace-only values preserve the exact existing default.
    monkeypatch.delenv(DATABASE_URL_ENV_VAR, raising=False)
    assert resolve_database_url() == DEFAULT_DATABASE_URL
    monkeypatch.setenv(DATABASE_URL_ENV_VAR, "   ")
    assert resolve_database_url() == DEFAULT_DATABASE_URL

    # Explicit temporary SQLite URL overrides cleanly and enforces foreign keys.
    temp_db_url = f"sqlite:///{tmp_path / 'isolated_demo.db'}"
    monkeypatch.setenv(DATABASE_URL_ENV_VAR, temp_db_url)
    assert resolve_database_url() == temp_db_url

    temp_engine = create_app_engine(resolve_database_url())
    try:
        with temp_engine.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
    finally:
        temp_engine.dispose()


def test_normalize_database_url_handles_postgres_and_preserves_sqlite():
    from app.database import normalize_database_url

    assert (
        normalize_database_url("postgres://user:pass@host:5432/db?sslmode=require")
        == "postgresql+psycopg://user:pass@host:5432/db?sslmode=require"
    )
    assert (
        normalize_database_url("postgresql://user:pass@host:5432/db")
        == "postgresql+psycopg://user:pass@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@host:5432/db")
        == "postgresql+psycopg://user:pass@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg2://user:pass@host:5432/db")
        == "postgresql+psycopg2://user:pass@host:5432/db"
    )
    assert normalize_database_url("sqlite:///./temp.db") == "sqlite:///./temp.db"


def test_vercel_entrypoint_exports_fastapi_app():
    from api.index import app as vercel_app
    from app.main import app as main_app

    assert vercel_app is main_app


def test_postgres_engine_uses_null_pool_and_disables_prepared_statements(
    monkeypatch: pytest.MonkeyPatch,
):
    from sqlalchemy.pool import NullPool
    import app.database as db_mod

    captured: list[tuple[str, dict]] = []
    fake_engine = object()

    def fake_create_engine(url: str, **kwargs):
        captured.append((url, kwargs))
        return fake_engine

    monkeypatch.setattr(db_mod, "create_engine", fake_create_engine)
    monkeypatch.setattr(db_mod, "enable_sqlite_foreign_keys", lambda _e: None)

    # Transaction Pooler / bare postgres:// URL normalized and configured with NullPool + prepare_threshold=None.
    result = db_mod.create_app_engine("postgres://user:pass@pooler.example.com:6543/postgres")
    assert result is fake_engine
    url, kwargs = captured[-1]
    assert url.startswith("postgresql+psycopg://")
    assert kwargs["poolclass"] is NullPool
    assert kwargs["connect_args"] == {"prepare_threshold": None}
    assert kwargs["pool_pre_ping"] is True

    # Session Pooler (port 5432) works identically.
    db_mod.create_app_engine("postgresql+psycopg://user:pass@pooler.example.com:5432/postgres")
    url_sess, kwargs_sess = captured[-1]
    assert url_sess.startswith("postgresql+psycopg://")
    assert kwargs_sess["poolclass"] is NullPool
    assert kwargs_sess["connect_args"] == {"prepare_threshold": None}
    assert kwargs_sess["pool_pre_ping"] is True

    # SQLite configuration remains unchanged (no NullPool, check_same_thread=False).
    db_mod.create_app_engine("sqlite:///./local_check.db")
    url_sq, kwargs_sq = captured[-1]
    assert url_sq == "sqlite:///./local_check.db"
    assert "poolclass" not in kwargs_sq
    assert kwargs_sq["connect_args"] == {"check_same_thread": False}
    assert kwargs_sq["pool_pre_ping"] is True
