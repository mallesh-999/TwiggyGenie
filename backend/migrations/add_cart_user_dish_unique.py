"""Explicit SQLite migration to add uq_cart_user_dish on cart_items.

Usage (always specify an explicit target database path):
    python migrations/add_cart_user_dish_unique.py --db-path /path/to/copy.db

Never targets backend/twiggy.db or root twiggy.db implicitly.
"""

import argparse
import sqlite3
from pathlib import Path

CONSTRAINT_NAME = "uq_cart_user_dish"


def find_duplicate_cart_items(conn: sqlite3.Connection) -> list[tuple[int, str, int]]:
    """Return (user_id, dish_id, row_count) tuples for any duplicate rows."""
    return conn.execute(
        """
        SELECT user_id, dish_id, COUNT(*) AS cnt
        FROM cart_items
        GROUP BY user_id, dish_id
        HAVING COUNT(*) > 1
        ORDER BY user_id, dish_id
        """
    ).fetchall()


def has_unique_constraint(conn: sqlite3.Connection) -> bool:
    """Check whether cart_items already defines uq_cart_user_dish."""
    table_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'cart_items'"
    ).fetchone()
    if table_sql_row is None or table_sql_row[0] is None:
        raise RuntimeError("Table 'cart_items' does not exist in target database")

    if CONSTRAINT_NAME in table_sql_row[0]:
        return True

    indexes = conn.execute("PRAGMA index_list('cart_items')").fetchall()
    for idx in indexes:
        idx_name, is_unique = idx[1], idx[2]
        if is_unique and idx_name == CONSTRAINT_NAME:
            return True
    return False


def migrate_sqlite_db(db_path: Path) -> str:
    """Recreate cart_items with UNIQUE(user_id, dish_id) named uq_cart_user_dish.

    Returns a short status string: 'applied' or 'skipped_already_exists'.
    Raises ValueError if duplicate rows exist or foreign-key checks fail.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    # isolation_level=None enables explicit BEGIN / COMMIT / ROLLBACK control.
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON")

        if has_unique_constraint(conn):
            return "skipped_already_exists"

        duplicates = find_duplicate_cart_items(conn)
        if duplicates:
            raise ValueError(
                f"Cannot apply {CONSTRAINT_NAME}; duplicate (user_id, dish_id) rows found: "
                f"{duplicates}"
            )

        conn.execute("BEGIN IMMEDIATE")
        try:
            row_count_before = conn.execute("SELECT COUNT(*) FROM cart_items").fetchone()[0]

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

            row_count_after = conn.execute("SELECT COUNT(*) FROM cart_items_new").fetchone()[0]
            if row_count_after != row_count_before:
                raise RuntimeError(
                    f"Row count mismatch during migration: before={row_count_before}, "
                    f"after={row_count_after}"
                )

            conn.execute("DROP TABLE cart_items")
            conn.execute("ALTER TABLE cart_items_new RENAME TO cart_items")
            conn.execute("CREATE INDEX ix_cart_items_id ON cart_items (id)")

            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_violations:
                raise ValueError(
                    f"Foreign key violations detected after migration: {fk_violations}"
                )

            conn.execute("COMMIT")
            return "applied"
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add UNIQUE(user_id, dish_id) constraint uq_cart_user_dish to cart_items."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Explicit path to the SQLite database file to migrate.",
    )
    args = parser.parse_args()
    status = migrate_sqlite_db(args.db_path)
    print(f"Migration result for {args.db_path}: {status}")


if __name__ == "__main__":
    main()
