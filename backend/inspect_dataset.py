
import json
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_DIR / "dataset"

# Automatically locate the extracted dataset
DATASET_DIR = next(
    DATASET_ROOT.rglob("restaurants.json")
).parent

print("Dataset location:", DATASET_DIR)

# Inspect JSON files
for filename in ["restaurants.json", "dishes.json", "intents.json"]:

    filepath = DATASET_DIR / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Data type:", type(data).__name__)

    if isinstance(data, list):
        print("Total records:", len(data))

        if data:
            print("\nFirst record:")
            print(json.dumps(data[0], indent=4))

    elif isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

# Inspect CSV files
for filename in ["restaurants.csv", "dishes.csv"]:

    filepath = DATASET_DIR / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)

    with open(filepath, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        print("Columns:", reader.fieldnames)
        print("First record:", next(reader, None))
