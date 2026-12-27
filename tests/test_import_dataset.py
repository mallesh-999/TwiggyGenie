"""Focused tests for backend/import_dataset.py guard and exit-code behavior."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

import import_dataset
from app.models.dish import Dish
from app.models.restaurant import Restaurant


def test_import_dataset_empty_db_imports_and_second_run_skips(
    db_session_factory: sessionmaker[Session],
    capsys,
):
    assert import_dataset.import_data(session_factory=db_session_factory) == 0
    out1 = capsys.readouterr().out
    assert "Restaurants imported: 120" in out1
    assert "Dishes imported: 3000" in out1

    with db_session_factory() as db:
        assert db.query(Restaurant).count() == 120
        assert db.query(Dish).count() == 3000

    # Re-running when both tables are populated skips safely with exit code 0.
    assert import_dataset.import_data(session_factory=db_session_factory) == 0
    out2 = capsys.readouterr().out
    assert "Dataset already imported!" in out2

    with db_session_factory() as db:
        assert db.query(Restaurant).count() == 120
        assert db.query(Dish).count() == 3000


def test_import_dataset_aborts_when_only_restaurants_populated(
    db_session_factory: sessionmaker[Session],
    capsys,
):
    with db_session_factory() as db:
        db.add(
            Restaurant(
                id="ONLY_R1",
                name="Partial Kitchen",
                city="Bengaluru",
                cuisine="South Indian",
                is_open=True,
            )
        )
        db.commit()

    assert import_dataset.import_data(session_factory=db_session_factory) == 1
    out = capsys.readouterr().out
    assert "partially populated" in out.lower()

    with db_session_factory() as db:
        assert [r.id for r in db.query(Restaurant).all()] == ["ONLY_R1"]
        assert db.query(Dish).count() == 0


def test_import_dataset_aborts_when_only_dishes_populated(
    test_engine: Engine,
    db_session_factory: sessionmaker[Session],
    capsys,
):
    # Temporarily disable FK checks on this isolated test connection to simulate orphaned partial state.
    with test_engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        conn.execute(
            text(
                "INSERT INTO dishes (id, restaurant_id, name, veg_type, jain_friendly, allergens, price) "
                "VALUES ('ONLY_D1', 'MISSING_R', 'Orphan Dish', 'veg', 0, '', 100)"
            )
        )
        conn.execute(text("PRAGMA foreign_keys=ON"))

    assert import_dataset.import_data(session_factory=db_session_factory) == 1
    out = capsys.readouterr().out
    assert "partially populated" in out.lower()

    with db_session_factory() as db:
        assert db.query(Restaurant).count() == 0
        assert [d.id for d in db.query(Dish).all()] == ["ONLY_D1"]


def test_import_dataset_failure_rolls_back_and_returns_nonzero(
    db_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    # Valid restaurant, followed by a dish pointing to a nonexistent restaurant to trigger FK failure.
    monkeypatch.setattr(
        import_dataset,
        "load_json",
        lambda path: (
            [
                {
                    "id": "RB_R1",
                    "name": "Rollback Kitchen",
                    "city": "Bengaluru",
                    "cuisine": "South Indian",
                    "is_open": True,
                }
            ]
            if path == import_dataset.RESTAURANTS_FILE
            else [
                {
                    "id": "RB_D1",
                    "restaurant_id": "DOES_NOT_EXIST",
                    "name": "Broken FK Dish",
                    "veg_type": "veg",
                    "jain_friendly": False,
                    "allergens": [],
                    "price": 150,
                }
            ]
        ),
    )

    assert import_dataset.import_data(session_factory=db_session_factory) == 1
    out = capsys.readouterr().out
    assert "import failed" in out.lower()
    assert "rolled back" in out.lower()

    # Entire transaction rolled back: no partial restaurant left behind.
    with db_session_factory() as db:
        assert db.query(Restaurant).count() == 0
        assert db.query(Dish).count() == 0
