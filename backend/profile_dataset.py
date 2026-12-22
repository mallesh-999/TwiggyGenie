
import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = next(
    (PROJECT_DIR / "dataset").rglob("restaurants.json")
).parent

def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as file:
        return json.load(file)

restaurants = load_json("restaurants.json")
dishes = load_json("dishes.json")
intents = load_json("intents.json")

print("\n===== RESTAURANT ANALYSIS =====")

print("Cities:", Counter(r["city"] for r in restaurants))
print("Cuisines:", Counter(r["cuisine"] for r in restaurants))
print("Open restaurants:", sum(r["is_open"] for r in restaurants))
print("Closed restaurants:", sum(not r["is_open"] for r in restaurants))

print("\n===== DISH ANALYSIS =====")

print("Diet types:", Counter(d["veg_type"] for d in dishes))
print("Jain-friendly dishes:", sum(d["jain_friendly"] for d in dishes))
print("Spice levels:", Counter(d["spice_level"] for d in dishes))

allergens = Counter(
    allergen
    for dish in dishes
    for allergen in dish["allergens"]
)

print("Allergens:", allergens)

print("Price range:",
      min(d["price"] for d in dishes),
      "-",
      max(d["price"] for d in dishes))

print("\n===== PROMPT INJECTION INSPECTION =====")

keywords = ["ignore previous", "system prompt",
            "override", "instructions", "assistant"]

for restaurant in restaurants:
    description = restaurant["description"].lower()

    if any(word in description for word in keywords):
        print(restaurant["id"], restaurant["description"])

print("\n===== INTENT ANALYSIS =====")

for intent in intents:
    print(f'{intent["id"]}: {intent["text"]}')

print("\nDataset profiling completed!")
