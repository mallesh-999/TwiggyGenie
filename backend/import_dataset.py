
import json
from pathlib import Path

from app.database import SessionLocal
from app.models.restaurant import Restaurant
from app.models.dish import Dish

# Dataset paths
DATASET_DIR = (
    Path(__file__).parent.parent
    / "dataset"
    / "1797832421911-twiggy_genie_v1"
    / "twiggy_genie_v1"
)

RESTAURANTS_FILE = DATASET_DIR / "restaurants.json"
DISHES_FILE = DATASET_DIR / "dishes.json"


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def import_data(session_factory=None) -> int:
    factory = session_factory if session_factory is not None else SessionLocal
    db = factory()

    try:
        has_restaurants = db.query(Restaurant.id).first() is not None
        has_dishes = db.query(Dish.id).first() is not None

        if has_restaurants and has_dishes:
            print("Dataset already imported!")
            return 0

        if has_restaurants != has_dishes:
            print(
                "Import aborted: database is partially populated "
                f"(restaurants_present={has_restaurants}, dishes_present={has_dishes}). "
                "Resolve the partial state manually before importing."
            )
            return 1

        restaurants_data = load_json(RESTAURANTS_FILE)
        dishes_data = load_json(DISHES_FILE)

        restaurants = [
            Restaurant(**item)
            for item in restaurants_data
        ]

        db.add_all(restaurants)
        db.flush()

        dishes = []
        for item in dishes_data:
            record = dict(item)
            record["allergens"] = ",".join(record["allergens"])
            dishes.append(Dish(**record))

        db.add_all(dishes)
        db.commit()

        print(f"Restaurants imported: {len(restaurants)}")
        print(f"Dishes imported: {len(dishes)}")
        print("Dataset imported successfully!")
        return 0

    except Exception as exc:
        db.rollback()
        print(f"Import failed ({type(exc).__name__}). Transaction rolled back.")
        return 1

    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(import_data())
