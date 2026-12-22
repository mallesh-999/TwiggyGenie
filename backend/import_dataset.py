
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


def import_data():
    db = SessionLocal()

    try:
        restaurants_data = load_json(RESTAURANTS_FILE)
        dishes_data = load_json(DISHES_FILE)

        # Avoid duplicate imports
        if db.query(Restaurant).first():
            print("Dataset already imported!")
            return

        restaurants = [
            Restaurant(**item)
            for item in restaurants_data
        ]

        db.add_all(restaurants)
        db.flush()

        dishes = []
        for item in dishes_data:
            item["allergens"] = ",".join(item["allergens"])

            dish = Dish(**item)
            dishes.append(dish)

        db.add_all(dishes)
        db.commit()

        print(f"Restaurants imported: {len(restaurants)}")
        print(f"Dishes imported: {len(dishes)}")
        print("Dataset imported successfully!")

    except Exception as e:
        db.rollback()
        print("Import failed:", e)

    finally:
        db.close()


if __name__ == "__main__":
    import_data()
