import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.cart import CartItem
from app.models.user import User
from app.routes.cart import add_to_cart
from migrations.add_cart_user_dish_unique import (
    CONSTRAINT_NAME,
    find_duplicate_cart_items,
    has_unique_constraint,
    migrate_sqlite_db,
)


def _create_legacy_db_copy(target: Path) -> None:
    """Create a self-contained legacy SQLite DB without uq_cart_user_dish."""
    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER NOT NULL PRIMARY KEY,
                token VARCHAR NOT NULL,
                city VARCHAR NOT NULL,
                address VARCHAR,
                diet VARCHAR NOT NULL,
                allergens JSON,
                default_budget INTEGER
            );
            CREATE TABLE restaurants (
                id VARCHAR NOT NULL PRIMARY KEY,
                name VARCHAR NOT NULL,
                city VARCHAR NOT NULL,
                cuisine VARCHAR NOT NULL,
                description VARCHAR,
                lat FLOAT,
                lng FLOAT,
                rating FLOAT,
                open_hours VARCHAR,
                is_open BOOLEAN,
                price_band INTEGER
            );
            CREATE TABLE dishes (
                id VARCHAR NOT NULL PRIMARY KEY,
                restaurant_id VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                veg_type VARCHAR NOT NULL,
                jain_friendly BOOLEAN,
                spice_level INTEGER,
                allergens VARCHAR,
                price INTEGER NOT NULL,
                prep_minutes INTEGER,
                rating FLOAT,
                FOREIGN KEY(restaurant_id) REFERENCES restaurants (id)
            );
            CREATE TABLE cart_items (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                restaurant_id VARCHAR NOT NULL,
                dish_id VARCHAR NOT NULL,
                quantity INTEGER NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users (id),
                FOREIGN KEY(restaurant_id) REFERENCES restaurants (id),
                FOREIGN KEY(dish_id) REFERENCES dishes (id)
            );
            CREATE INDEX ix_cart_items_id ON cart_items (id);
            CREATE TABLE orders (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                restaurant_id VARCHAR NOT NULL,
                total_price INTEGER NOT NULL,
                status VARCHAR(16) DEFAULT 'pending' NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users (id),
                FOREIGN KEY(restaurant_id) REFERENCES restaurants (id)
            );
            CREATE TABLE order_items (
                id INTEGER NOT NULL PRIMARY KEY,
                order_id INTEGER NOT NULL,
                dish_id VARCHAR NOT NULL,
                dish_name VARCHAR NOT NULL,
                unit_price INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                subtotal INTEGER NOT NULL,
                FOREIGN KEY(order_id) REFERENCES orders (id) ON DELETE CASCADE,
                FOREIGN KEY(dish_id) REFERENCES dishes (id)
            );
            INSERT INTO users (id, token, city, address, diet, allergens, default_budget)
            VALUES (1, 'legacy-plaintext-test-token-value-123456', 'Bengaluru', NULL, 'veg', '["peanut"]', 500);
            INSERT INTO restaurants (id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band)
            VALUES ('R001', 'Legacy Resto', 'Bengaluru', 'South Indian', 'Fresh.', 12.9, 77.6, 4.5, '09:00-22:00', 1, 2);
            INSERT INTO dishes (id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens, price, prep_minutes, rating)
            VALUES ('D0001', 'R001', 'Masala Dosa', 'veg', 0, 3, '', 200, 12, 4.4);
            INSERT INTO cart_items (id, user_id, restaurant_id, dish_id, quantity)
            VALUES (1, 1, 'R001', 'D0001', 2);
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_unique_constraint_exists_in_test_db_schema(test_engine: Engine):
    with test_engine.connect() as conn:
        ddl = conn.execute(
            text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'cart_items'")
        ).scalar()
        assert ddl is not None
        assert CONSTRAINT_NAME in ddl
        assert "UNIQUE (user_id, dish_id)" in ddl

        indexes = conn.execute(text("PRAGMA index_list('cart_items')")).fetchall()
        unique_indexes = [idx for idx in indexes if idx[2] == 1]
        assert len(unique_indexes) == 1
        idx_cols = conn.execute(
            text(f"PRAGMA index_info('{unique_indexes[0][1]}')")
        ).fetchall()
        assert [col[2] for col in idx_cols] == ["user_id", "dish_id"]


def test_duplicate_user_dish_rejected_by_sqlite(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    first = CartItem(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        dish_id="D_TEST_1",
        quantity=2,
    )
    db_session.add(first)
    db_session.commit()

    duplicate = CartItem(
        user_id=auth_user["user_id"],
        restaurant_id="R_TEST_1",
        dish_id="D_TEST_1",
        quantity=5,
    )
    db_session.add(duplicate)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
    rows = (
        db_session.query(CartItem)
        .filter(CartItem.user_id == auth_user["user_id"])
        .all()
    )
    assert len(rows) == 1
    assert rows[0].quantity == 2


def test_different_users_can_add_same_dish(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
    second_user: dict,
):
    r1 = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=auth_user["headers"])
    r2 = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=3", headers=second_user["headers"])

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert client.get("/api/cart/", headers=auth_user["headers"]).json()["items"][0]["quantity"] == 1
    assert client.get("/api/cart/", headers=second_user["headers"]).json()["items"][0]["quantity"] == 3


def test_same_user_can_add_different_dishes(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    r1 = client.post("/api/cart/items?dish_id=D_TEST_1&quantity=1", headers=auth_user["headers"])
    r2 = client.post("/api/cart/items?dish_id=D_TEST_2&quantity=2", headers=auth_user["headers"])

    assert r1.status_code == 200
    assert r2.status_code == 200
    cart = client.get("/api/cart/", headers=auth_user["headers"]).json()
    assert cart["total_items"] == 2
    assert {i["dish_id"] for i in cart["items"]} == {"D_TEST_1", "D_TEST_2"}


def test_add_to_cart_handles_integrity_error_cleanly_and_keeps_session_usable(
    db_session: Session,
    seeded_catalog: dict,
    auth_user: dict,
):
    user = db_session.query(User).filter(User.id == auth_user["user_id"]).first()

    # Simulate a concurrent race where another request inserts the row before commit.
    original_commit = db_session.commit

    def fail_unique():
        raise IntegrityError("INSERT INTO cart_items", {}, Exception("UNIQUE constraint failed: cart_items.user_id, cart_items.dish_id"))

    db_session.commit = fail_unique
    try:
        with pytest.raises(HTTPException) as exc_info:
            add_to_cart(
                dish_id="D_TEST_1",
                quantity=2,
                db=db_session,
                current_user=user,
            )
    finally:
        db_session.commit = original_commit

    assert exc_info.value.status_code == 409
    assert "sqlite" not in exc_info.value.detail.lower()
    assert "constraint" not in exc_info.value.detail.lower()
    assert exc_info.value.detail == "Item already exists in cart; please retry"

    # Session must remain healthy after rollback and have zero persisted cart items.
    assert db_session.query(CartItem).filter(CartItem.user_id == auth_user["user_id"]).count() == 0


def test_migration_preserves_data_constraints_indexes_and_is_idempotent(tmp_path: Path):
    migrated_db = tmp_path / "isolated_copy.db"
    _create_legacy_db_copy(migrated_db)

    conn = sqlite3.connect(str(migrated_db))
    try:
        assert not has_unique_constraint(conn)
        assert find_duplicate_cart_items(conn) == []
        before_rows = conn.execute(
            "SELECT id, user_id, restaurant_id, dish_id, quantity FROM cart_items ORDER BY id"
        ).fetchall()
        before_restaurants = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
        before_dishes = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        before_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        before_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        before_order_items = conn.execute("SELECT COUNT(*) FROM order_items").fetchone()[0]
    finally:
        conn.close()

    # Apply migration on the isolated copy.
    assert migrate_sqlite_db(migrated_db) == "applied"
    # Running a second time must be a safe no-op.
    assert migrate_sqlite_db(migrated_db) == "skipped_already_exists"

    conn = sqlite3.connect(str(migrated_db))
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        assert has_unique_constraint(conn)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

        # Data preserved verbatim (including original row IDs).
        after_rows = conn.execute(
            "SELECT id, user_id, restaurant_id, dish_id, quantity FROM cart_items ORDER BY id"
        ).fetchall()
        assert after_rows == before_rows

        # Unrelated tables untouched.
        assert conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0] == before_restaurants
        assert conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0] == before_dishes
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == before_users
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == before_orders
        assert conn.execute("SELECT COUNT(*) FROM order_items").fetchone()[0] == before_order_items

        # Index and all 3 foreign keys preserved.
        idx_names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'cart_items'").fetchall()}
        assert "ix_cart_items_id" in idx_names

        fks = conn.execute("PRAGMA foreign_key_list('cart_items')").fetchall()
        fk_targets = {(fk[3], fk[2], fk[4]) for fk in fks}
        assert fk_targets == {
            ("user_id", "users", "id"),
            ("restaurant_id", "restaurants", "id"),
            ("dish_id", "dishes", "id"),
        }

        # Constraint actually blocks duplicates on the migrated DB.
        if after_rows:
            _, u_id, r_id, d_id, _ = after_rows[0]
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO cart_items (user_id, restaurant_id, dish_id, quantity) VALUES (?, ?, ?, ?)",
                    (u_id, r_id, d_id, 1),
                )
    finally:
        conn.close()


def test_migration_aborts_cleanly_when_duplicates_exist(tmp_path: Path):
    dup_db = tmp_path / "dup_copy.db"
    _create_legacy_db_copy(dup_db)

    conn = sqlite3.connect(str(dup_db))
    try:
        user_id, rest_id, dish_id = conn.execute(
            "SELECT user_id, restaurant_id, dish_id FROM cart_items LIMIT 1"
        ).fetchone()
        conn.execute(
            "INSERT INTO cart_items (user_id, restaurant_id, dish_id, quantity) VALUES (?, ?, ?, ?)",
            (user_id, rest_id, dish_id, 4),
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(ValueError, match="duplicate"):
        migrate_sqlite_db(dup_db)

    # Confirm migration aborted without deleting rows or altering the schema.
    conn = sqlite3.connect(str(dup_db))
    try:
        assert not has_unique_constraint(conn)
        assert len(find_duplicate_cart_items(conn)) == 1
        assert conn.execute("SELECT COUNT(*) FROM cart_items").fetchone()[0] == 2
    finally:
        conn.close()
