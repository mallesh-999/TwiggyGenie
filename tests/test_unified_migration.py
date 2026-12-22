import shutil
import sqlite3
from pathlib import Path

import pytest

from app.auth import hash_token
from migrations.add_cart_user_dish_unique import CONSTRAINT_NAME, has_unique_constraint
from migrations.migrate_auth_and_cart import (
    create_verified_backup,
    is_sha256_hex,
    migrate_database,
)


def _copy_real_backend_db(target: Path) -> None:
    """Create a self-contained legacy SQLite DB (missing token_expires_at and uq_cart_user_dish)."""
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


def test_unified_migration_converts_plaintext_tokens_adds_expiry_and_cart_constraint(
    tmp_path: Path,
):
    db_path = tmp_path / "copy.db"
    backup_dir = tmp_path / "backups"
    _copy_real_backend_db(db_path)

    # Read pre-migration state in memory only (never log or assert raw values in output).
    con = sqlite3.connect(str(db_path))
    try:
        user_id, raw_tok, city, addr, diet, allergens, budget = con.execute(
            "SELECT id, token, city, address, diet, allergens, default_budget FROM users LIMIT 1"
        ).fetchone()
        assert not is_sha256_hex(raw_tok)
        expected_hash = hash_token(raw_tok)
        cart_before = con.execute(
            "SELECT id, user_id, restaurant_id, dish_id, quantity FROM cart_items ORDER BY id"
        ).fetchall()
        counts_before = {
            t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            for t in ("restaurants", "dishes", "users", "cart_items", "orders", "order_items")
        }
    finally:
        con.close()

    result = migrate_database(db_path, backup_dir=backup_dir)

    assert result["status"] == "applied"
    assert result["added_token_expires_at"] is True
    assert result["tokens_hashed"] == 1
    assert result["tokens_already_hashed"] == 0
    assert result["added_cart_unique_constraint"] is True
    assert result["foreign_key_violations"] == 0
    assert result["table_row_counts"] == counts_before

    # Verify backup exists, is readable, and still contains the pre-migration schema.
    backup_path = Path(result["backup_path"])
    assert backup_path.exists()
    assert backup_path.parent == backup_dir
    bcon = sqlite3.connect(str(backup_path))
    try:
        assert bcon.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not has_unique_constraint(bcon)
        b_cols = [r[1] for r in bcon.execute("PRAGMA table_info('users')").fetchall()]
        assert "token_expires_at" not in b_cols
        assert bcon.execute("SELECT token FROM users WHERE id = ?", (user_id,)).fetchone()[0] == raw_tok
    finally:
        bcon.close()

    # Verify migrated DB state.
    mcon = sqlite3.connect(str(db_path))
    try:
        mcon.execute("PRAGMA foreign_keys = ON")
        u_cols = [r[1] for r in mcon.execute("PRAGMA table_info('users')").fetchall()]
        assert "token_expires_at" in u_cols

        row = mcon.execute(
            "SELECT id, token, token_expires_at, city, address, diet, allergens, default_budget "
            "FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        assert row == (user_id, expected_hash, None, city, addr, diet, allergens, budget)
        assert has_unique_constraint(mcon)
        assert mcon.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            mcon.execute(
                "SELECT id, user_id, restaurant_id, dish_id, quantity FROM cart_items ORDER BY id"
            ).fetchall()
            == cart_before
        )
        # All 3 FKs and index preserved on cart_items.
        fks = {(fk[3], fk[2], fk[4]) for fk in mcon.execute("PRAGMA foreign_key_list('cart_items')").fetchall()}
        assert fks == {
            ("user_id", "users", "id"),
            ("restaurant_id", "restaurants", "id"),
            ("dish_id", "dishes", "id"),
        }
        idx_names = {
            r[0]
            for r in mcon.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'cart_items'"
            ).fetchall()
        }
        assert "ix_cart_items_id" in idx_names
    finally:
        mcon.close()

    # Safe idempotent re-execution performs no modifications and creates no extra backup.
    second = migrate_database(db_path, backup_dir=backup_dir)
    assert second["status"] == "no_changes_needed"
    assert second["backup_path"] is None
    assert second["tokens_hashed"] == 0
    assert second["tokens_already_hashed"] == 1
    assert len(list(backup_dir.glob("*.db"))) == 1


def test_already_hashed_tokens_are_not_double_hashed(tmp_path: Path):
    db_path = tmp_path / "mixed_tokens.db"
    _copy_real_backend_db(db_path)

    already_hashed = hash_token("some-existing-high-entropy-token")
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            "INSERT INTO users (id, token, city, address, diet, allergens, default_budget) "
            "VALUES (2, ?, 'Pune', NULL, 'veg', '[]', 500)",
            (already_hashed,),
        )
        con.commit()
    finally:
        con.close()

    result = migrate_database(db_path, backup_dir=tmp_path / "backups")
    assert result["status"] == "applied"
    assert result["tokens_hashed"] == 1
    assert result["tokens_already_hashed"] == 1

    con = sqlite3.connect(str(db_path))
    try:
        tok2 = con.execute("SELECT token FROM users WHERE id = 2").fetchone()[0]
        assert tok2 == already_hashed
    finally:
        con.close()


def test_unified_migration_aborts_safely_on_duplicate_cart_items(tmp_path: Path):
    db_path = tmp_path / "dup.db"
    backup_dir = tmp_path / "backups"
    _copy_real_backend_db(db_path)

    con = sqlite3.connect(str(db_path))
    try:
        u_id, r_id, d_id = con.execute(
            "SELECT user_id, restaurant_id, dish_id FROM cart_items LIMIT 1"
        ).fetchone()
        raw_tok = con.execute("SELECT token FROM users LIMIT 1").fetchone()[0]
        con.execute(
            "INSERT INTO cart_items (user_id, restaurant_id, dish_id, quantity) VALUES (?, ?, ?, ?)",
            (u_id, r_id, d_id, 3),
        )
        con.commit()
    finally:
        con.close()

    with pytest.raises(ValueError, match="duplicate"):
        migrate_database(db_path, backup_dir=backup_dir)

    # Verify nothing was modified and no backup was even created before abort.
    assert not backup_dir.exists()
    con = sqlite3.connect(str(db_path))
    try:
        assert not has_unique_constraint(con)
        assert "token_expires_at" not in [r[1] for r in con.execute("PRAGMA table_info('users')").fetchall()]
        assert con.execute("SELECT COUNT(*) FROM cart_items").fetchone()[0] == 2
        assert con.execute("SELECT token FROM users LIMIT 1").fetchone()[0] == raw_tok
    finally:
        con.close()


def test_unified_migration_rolls_back_on_mid_transaction_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_path = tmp_path / "rollback.db"
    backup_dir = tmp_path / "backups"
    _copy_real_backend_db(db_path)

    con = sqlite3.connect(str(db_path))
    try:
        raw_tok = con.execute("SELECT token FROM users LIMIT 1").fetchone()[0]
    finally:
        con.close()

    # Force a failure after ALTER TABLE and token hashing (at post-migration check).
    import migrations.migrate_auth_and_cart as mig_mod

    def fake_has_uq(conn):
        if getattr(fake_has_uq, "calls", 0) == 0:
            fake_has_uq.calls = 1
            return False
        raise RuntimeError("simulated mid-transaction failure")

    monkeypatch.setattr(mig_mod, "has_unique_constraint", fake_has_uq)

    with pytest.raises(RuntimeError, match="simulated mid-transaction failure"):
        migrate_database(db_path, backup_dir=backup_dir)

    # Full rollback verified: schema, tokens, and cart rows all reverted.
    con = sqlite3.connect(str(db_path))
    try:
        assert "token_expires_at" not in [r[1] for r in con.execute("PRAGMA table_info('users')").fetchall()]
        assert con.execute("SELECT token FROM users LIMIT 1").fetchone()[0] == raw_tok
        assert CONSTRAINT_NAME not in con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'cart_items'"
        ).fetchone()[0]
        assert con.execute("SELECT COUNT(*) FROM cart_items").fetchone()[0] == 1
    finally:
        con.close()


def test_unified_migration_migrated_db_works_with_app_auth_and_cart(tmp_path: Path):
    """End-to-end check: migrated copy authenticates legacy token and enforces uniqueness."""
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from app.database import create_app_engine, get_db
    from app.main import app

    db_path = tmp_path / "e2e.db"
    _copy_real_backend_db(db_path)

    con = sqlite3.connect(str(db_path))
    try:
        raw_tok = con.execute("SELECT token FROM users LIMIT 1").fetchone()[0]
    finally:
        con.close()

    migrate_database(db_path, backup_dir=tmp_path / "backups")

    eng = create_app_engine(f"sqlite:///{db_path}")
    Sess = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    def override_get_db():
        s = Sess()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            hdr = {"Authorization": f"Bearer {raw_tok}"}
            me = client.get("/api/auth/me", headers=hdr)
            assert me.status_code == 200
            assert me.json()["user_id"] == 1

            cart = client.get("/api/cart/", headers=hdr)
            assert cart.status_code == 200
            assert cart.json()["total_items"] == 1
    finally:
        app.dependency_overrides.clear()
        eng.dispose()


def test_create_verified_backup_produces_consistent_copy(tmp_path: Path):
    db_path = tmp_path / "src.db"
    _copy_real_backend_db(db_path)

    backup_path = create_verified_backup(db_path, backup_dir=tmp_path / "bkp")
    assert backup_path.exists()
    assert backup_path.stat().st_size > 0
    con = sqlite3.connect(str(backup_path))
    try:
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert con.execute("SELECT COUNT(*) FROM dishes").fetchone()[0] == 1
    finally:
        con.close()
