"""Unified safe SQLite migration for Increment 11 (auth) & Increment 8 (cart).

Applies:
1. users:
   - Adds nullable `token_expires_at DATETIME` if missing.
   - Hashes existing plaintext bearer tokens with SHA-256 (skips values already
     formatted as 64-character lowercase SHA-256 hex digests).
   - Preserves user IDs and all other user data.
2. cart_items:
   - Adds named constraint `uq_cart_user_dish UNIQUE (user_id, dish_id)` if missing.
   - Aborts safely if duplicate `(user_id, dish_id)` rows exist (never deletes/merges).

Usage (explicit --db-path is mandatory; never defaults to a project database):
    python migrations/migrate_auth_and_cart.py --db-path /path/to/database.db
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

if __package__:
    from .add_cart_user_dish_unique import (
        CONSTRAINT_NAME,
        find_duplicate_cart_items,
        has_unique_constraint,
    )
else:
    from add_cart_user_dish_unique import (
        CONSTRAINT_NAME,
        find_duplicate_cart_items,
        has_unique_constraint,
    )

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_TABLES = ("users", "cart_items", "restaurants", "dishes")
REQUIRED_USER_COLUMNS = {
    "id",
    "token",
    "city",
    "address",
    "diet",
    "allergens",
    "default_budget",
}
REQUIRED_CART_COLUMNS = {
    "id",
    "user_id",
    "restaurant_id",
    "dish_id",
    "quantity",
}


def is_sha256_hex(value: str | None) -> bool:
    """Return True if value already looks like a SHA-256 lowercase hex digest."""
    return isinstance(value, str) and bool(SHA256_HEX_RE.match(value))


def _sha256_hex(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _get_table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows if not row[0].startswith("sqlite_")]


def _get_table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return {row[1] for row in rows}


def _get_table_counts(conn: sqlite3.Connection, tables: list[str]) -> dict[str, int]:
    return {
        tbl: conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
        for tbl in tables
    }


def create_verified_backup(db_path: Path, backup_dir: Path | None = None) -> Path:
    """Create a consistent SQLite backup using the online backup API and verify it."""
    target_dir = backup_dir if backup_dir is not None else db_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = target_dir / f"{db_path.stem}.backup-{timestamp}.db"
    counter = 1
    while backup_path.exists():
        backup_path = target_dir / f"{db_path.stem}.backup-{timestamp}-{counter}.db"
        counter += 1

    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(str(backup_path))
    try:
        src.backup(dst)
        tables = _get_table_names(src)
        src_counts = _get_table_counts(src, tables)
        dst_counts = _get_table_counts(dst, tables)
        integrity = dst.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Backup integrity check failed: {integrity}")
        if dst_counts != src_counts:
            raise RuntimeError(
                f"Backup row count mismatch: source={src_counts}, backup={dst_counts}"
            )
    except Exception:
        dst.close()
        src.close()
        if backup_path.exists():
            backup_path.unlink()
        raise
    else:
        dst.close()
        src.close()

    return backup_path


def _validate_schema(conn: sqlite3.Connection) -> tuple[bool, bool]:
    """Validate required tables/columns and return (needs_expiry_col, needs_cart_uq)."""
    tables = set(_get_table_names(conn))
    missing_tables = [t for t in REQUIRED_TABLES if t not in tables]
    if missing_tables:
        raise ValueError(f"Missing required tables: {missing_tables}")

    user_cols = _get_table_columns(conn, "users")
    missing_user_cols = sorted(REQUIRED_USER_COLUMNS - user_cols)
    if missing_user_cols:
        raise ValueError(f"Table 'users' missing required columns: {missing_user_cols}")

    cart_cols = _get_table_columns(conn, "cart_items")
    missing_cart_cols = sorted(REQUIRED_CART_COLUMNS - cart_cols)
    if missing_cart_cols:
        raise ValueError(f"Table 'cart_items' missing required columns: {missing_cart_cols}")

    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_violations:
        raise ValueError(
            f"Pre-existing foreign key violations detected: {fk_violations}"
        )

    needs_expiry_col = "token_expires_at" not in user_cols
    needs_cart_uq = not has_unique_constraint(conn)
    return needs_expiry_col, needs_cart_uq


def migrate_database(
    db_path: Path,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely migrate a SQLite database for Increment 11 auth and Increment 8 cart."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    # Pre-flight read-only validation before creating backup or modifying data.
    ro_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        needs_expiry_col, needs_cart_uq = _validate_schema(ro_conn)
        if needs_cart_uq:
            duplicates = find_duplicate_cart_items(ro_conn)
            if duplicates:
                raise ValueError(
                    f"Cannot apply {CONSTRAINT_NAME}; duplicate (user_id, dish_id) rows "
                    f"found: {duplicates}"
                )

        user_tokens = ro_conn.execute("SELECT id, token FROM users ORDER BY id").fetchall()
        plaintext_ids = [uid for uid, tok in user_tokens if not is_sha256_hex(tok)]
        already_hashed_count = len(user_tokens) - len(plaintext_ids)
        tables_before = _get_table_names(ro_conn)
        counts_before = _get_table_counts(ro_conn, tables_before)

        # Ensure hashing plaintext tokens cannot collide with existing/new hashes.
        planned_hashes: set[str] = set()
        for uid, tok in user_tokens:
            if tok is None or not isinstance(tok, str) or not tok:
                raise ValueError(f"User id={uid} has an invalid empty token value")
            final_hash = tok if is_sha256_hex(tok) else _sha256_hex(tok)
            if final_hash in planned_hashes:
                raise ValueError(
                    "Token hash collision detected; aborting without modifying data"
                )
            planned_hashes.add(final_hash)
    finally:
        ro_conn.close()

    if not needs_expiry_col and not needs_cart_uq and not plaintext_ids:
        return {
            "status": "no_changes_needed",
            "backup_path": None,
            "added_token_expires_at": False,
            "tokens_hashed": 0,
            "tokens_already_hashed": already_hashed_count,
            "added_cart_unique_constraint": False,
            "table_row_counts": counts_before,
            "foreign_key_violations": 0,
        }

    backup_path = create_verified_backup(db_path, backup_dir=backup_dir)

    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            users_non_token_before = conn.execute(
                """
                SELECT id, city, address, diet, allergens, default_budget
                FROM users
                ORDER BY id
                """
            ).fetchall()
            cart_rows_before = conn.execute(
                """
                SELECT id, user_id, restaurant_id, dish_id, quantity
                FROM cart_items
                ORDER BY id
                """
            ).fetchall()

            # 1. Users table: add token_expires_at column if missing.
            if needs_expiry_col:
                conn.execute(
                    "ALTER TABLE users ADD COLUMN token_expires_at DATETIME"
                )

            # 2. Users table: hash plaintext bearer tokens only.
            tokens_hashed = 0
            for uid, tok in conn.execute("SELECT id, token FROM users ORDER BY id").fetchall():
                if not is_sha256_hex(tok):
                    conn.execute(
                        "UPDATE users SET token = ? WHERE id = ?",
                        (_sha256_hex(tok), uid),
                    )
                    tokens_hashed += 1

            # 3. Cart table: recreate with uq_cart_user_dish if missing.
            if needs_cart_uq:
                conn.execute(
                    """
                    CREATE TABLE cart_items_new (
                        id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        restaurant_id VARCHAR NOT NULL,
                        dish_id VARCHAR NOT NULL,
                        quantity INTEGER NOT NULL,
                        PRIMARY KEY (id),
                        CONSTRAINT uq_cart_user_dish UNIQUE (user_id, dish_id),
                        FOREIGN KEY(user_id) REFERENCES users (id),
                        FOREIGN KEY(restaurant_id) REFERENCES restaurants (id),
                        FOREIGN KEY(dish_id) REFERENCES dishes (id)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO cart_items_new (id, user_id, restaurant_id, dish_id, quantity)
                    SELECT id, user_id, restaurant_id, dish_id, quantity
                    FROM cart_items
                    ORDER BY id
                    """
                )
                conn.execute("DROP TABLE cart_items")
                conn.execute("ALTER TABLE cart_items_new RENAME TO cart_items")
                conn.execute("CREATE INDEX ix_cart_items_id ON cart_items (id)")

            # Post-migration in-transaction verification before COMMIT.
            users_non_token_after = conn.execute(
                """
                SELECT id, city, address, diet, allergens, default_budget
                FROM users
                ORDER BY id
                """
            ).fetchall()
            if users_non_token_after != users_non_token_before:
                raise RuntimeError("User non-token data changed unexpectedly during migration")

            cart_rows_after = conn.execute(
                """
                SELECT id, user_id, restaurant_id, dish_id, quantity
                FROM cart_items
                ORDER BY id
                """
            ).fetchall()
            if cart_rows_after != cart_rows_before:
                raise RuntimeError("Cart row data changed unexpectedly during migration")

            counts_after = _get_table_counts(conn, tables_before)
            if counts_after != counts_before:
                raise RuntimeError(
                    f"Table row counts changed during migration: "
                    f"before={counts_before}, after={counts_after}"
                )

            if "token_expires_at" not in _get_table_columns(conn, "users"):
                raise RuntimeError("Column users.token_expires_at missing after migration")

            if not has_unique_constraint(conn):
                raise RuntimeError(f"Constraint {CONSTRAINT_NAME} missing after migration")

            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_violations:
                raise ValueError(
                    f"Foreign key violations detected after migration: {fk_violations}"
                )

            conn.execute("COMMIT")
            return {
                "status": "applied",
                "backup_path": str(backup_path),
                "added_token_expires_at": needs_expiry_col,
                "tokens_hashed": tokens_hashed,
                "tokens_already_hashed": already_hashed_count,
                "added_cart_unique_constraint": needs_cart_uq,
                "table_row_counts": counts_after,
                "foreign_key_violations": 0,
            }
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Safely migrate SQLite DB for hashed/expiring tokens and cart uniqueness."
        )
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Explicit path to the SQLite database file to migrate.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Optional directory for the verified backup (defaults to db_path's folder).",
    )
    args = parser.parse_args()
    result = migrate_database(args.db_path, backup_dir=args.backup_dir)
    print(f"Migration status: {result['status']}")
    print(f"Backup path: {result['backup_path']}")
    print(f"Added users.token_expires_at: {result['added_token_expires_at']}")
    print(f"Tokens hashed: {result['tokens_hashed']}")
    print(f"Tokens already hashed (skipped): {result['tokens_already_hashed']}")
    print(f"Added {CONSTRAINT_NAME}: {result['added_cart_unique_constraint']}")
    print(f"Foreign key violations: {result['foreign_key_violations']}")
    print(f"Row counts: {result['table_row_counts']}")


if __name__ == "__main__":
    main()
