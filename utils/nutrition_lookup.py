"""
MacroSnap - Nutrition Lookup
Maps food labels + portion weights to macro values.
Falls back to USDA FoodData Central API if food not in local DB.
"""

import json
import os
import re
import requests
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nutrition_db.json")

USDA_API_KEY    = os.environ.get("USDA_API_KEY", "DEMO_KEY")
USDA_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"


def load_local_db() -> dict:
    with open(DB_PATH, "r") as f:
        return json.load(f)


LOCAL_DB = load_local_db()


def _normalise_label(label: str) -> str:
    """Normalise classifier output to match DB keys."""
    label = label.lower().strip()
    label = re.sub(r"[^a-z0-9_]", "_", label)
    label = re.sub(r"_+", "_", label)
    label = label.strip("_")
    return label


def _fuzzy_match(label: str, db: dict) -> Optional[str]:
    """Try partial substring matches against DB keys."""
    for key in db:
        if key in label or label in key:
            return key
    # word-by-word
    words = label.split("_")
    for key in db:
        for word in words:
            if len(word) > 3 and word in key:
                return key
    return None


def lookup_usda(food_name: str) -> Optional[dict]:
    """Query USDA FoodData Central for nutrition per 100g."""
    try:
        params = {
            "query":    food_name.replace("_", " "),
            "api_key":  USDA_API_KEY,
            "pageSize": 1,
            "dataType": "Survey (FNDDS)",
        }
        resp = requests.get(USDA_SEARCH_URL, params=params, timeout=5)
        resp.raise_for_status()
        data  = resp.json()
        foods = data.get("foods", [])
        if not foods:
            return None
        food      = foods[0]
        nutrients = {n["nutrientName"]: n["value"] for n in food.get("foodNutrients", [])}

        def get(name, *aliases):
            for key in [name] + list(aliases):
                for k, v in nutrients.items():
                    if key.lower() in k.lower():
                        return float(v)
            return 0.0

        return {
            "calories":  get("Energy", "Calories"),
            "protein":   get("Protein"),
            "carbs":     get("Carbohydrate"),
            "fat":       get("Total lipid", "Fat"),
            "serving_g": 100,
        }
    except Exception:
        return None


def get_nutrition(food_label: str, portion_g: float) -> dict:
    """
    Returns macro dict scaled to portion_g.
    Priority: local DB → fuzzy match → USDA API → default fallback.
    """
    label = _normalise_label(food_label)

    # 1. Exact local DB hit
    if label in LOCAL_DB:
        row   = LOCAL_DB[label]
        scale = portion_g / row.get("serving_g", 100)
        return _make_result(label, portion_g, row, scale, "local")

    # 2. Fuzzy match in local DB
    fuzzy = _fuzzy_match(label, LOCAL_DB)
    if fuzzy:
        row   = LOCAL_DB[fuzzy]
        scale = portion_g / row.get("serving_g", 100)
        return _make_result(label, portion_g, row, scale, "local")

    # 3. USDA API
    usda = lookup_usda(food_label)
    if usda:
        scale = portion_g / 100.0
        return _make_result(label, portion_g, usda, scale, "usda")

    # 4. Default fallback (average mixed meal per 100g)
    scale = portion_g / 100.0
    default_row = {"calories": 200, "protein": 10, "carbs": 25, "fat": 8}
    return _make_result(label, portion_g, default_row, scale, "default")


def _make_result(label: str, portion_g: float, row: dict, scale: float, source: str) -> dict:
    return {
        "food":      label,
        "portion_g": round(portion_g, 1),
        "calories":  round(row["calories"] * scale, 1),
        "protein_g": round(row["protein"]  * scale, 1),
        "carbs_g":   round(row["carbs"]    * scale, 1),
        "fat_g":     round(row["fat"]      * scale, 1),
        "source":    source,
    }


def aggregate_totals(items: list) -> dict:
    """Sum macros across all detected items."""
    total = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    for item in items:
        for key in total:
            total[key] += item.get(key, 0.0)
    return {k: round(v, 1) for k, v in total.items()}