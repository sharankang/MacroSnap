"""
MacroSnap - Fridge Scanner
==========================
Detects visible food items / ingredients from a fridge photo or video frame,
then suggests recipes using a built-in rule-based recipe engine.

No external API needed — works fully offline.
Optional: pass gemini_api_key for richer AI-generated recipes.
"""

import cv2
import numpy as np
import re
from typing import Optional


# ─── COCO label → ingredient name mapping ────────────────────────────────────
# YOLOv8n-seg is trained on COCO80. We map every COCO food/container
# label to a plain ingredient name.
COCO_TO_INGREDIENT = {
    # Direct food items
    "apple":       "apple",
    "banana":      "banana",
    "orange":      "orange",
    "broccoli":    "broccoli",
    "carrot":      "carrot",
    "hot dog":     "sausage",
    "pizza":       "pizza",
    "donut":       "donut",
    "cake":        "cake",
    "sandwich":    "bread",
    "bowl":        "leftovers",
    "cup":         "drink",
    "bottle":      "sauce/drink",
    "wine glass":  "drink",
    "egg":         "eggs",
    # Common fridge items often detected as objects
    "cell phone":  None,   # skip
    "remote":      None,
    "book":        None,
    "scissors":    None,
}

# Extra ingredient detection via color/shape heuristics when YOLO
# doesn't have a specific class for fridge items
VISUAL_INGREDIENT_HINTS = [
    # (lower_hsv, upper_hsv, ingredient_name, min_area_fraction)
    # Red items (tomatoes, strawberries, peppers)
    (np.array([0,  120, 70]),  np.array([10, 255, 255]),  "tomato/pepper",   0.005),
    (np.array([160,120, 70]),  np.array([180,255,255]),   "tomato/pepper",   0.005),
    # Green (lettuce, cucumber, herbs)
    (np.array([35, 60, 40]),   np.array([85, 255, 200]),  "greens/cucumber", 0.008),
    # Yellow (cheese, lemon, corn)
    (np.array([20, 100, 100]), np.array([35, 255, 255]),  "cheese/lemon",    0.008),
    # White/light (milk carton, yogurt, eggs in tray)
    (np.array([0,  0,  200]),  np.array([180,30, 255]),   "dairy/eggs",      0.020),
    # Brown/red-brown (meat, deli)
    (np.array([5,  50, 60]),   np.array([20, 200, 180]),  "meat/deli",       0.015),
]


def detect_fridge_items(image_bgr: np.ndarray, yolo_model) -> list:
    """
    Run YOLO on fridge image, collect ingredient names,
    supplement with color-based heuristics.
    Returns deduplicated list of ingredient strings.
    """
    h, w = image_bgr.shape[:2]
    ingredients = set()

    # ── YOLO pass ─────────────────────────────────────────────────────────────
    results = yolo_model(image_bgr, conf=0.20, verbose=False)
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            label = result.names[int(box.cls[0])].lower()
            ingredient = COCO_TO_INGREDIENT.get(label)
            if ingredient:
                ingredients.add(ingredient)

    # ── Color heuristic pass ──────────────────────────────────────────────────
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    total_px = h * w
    for lo, hi, name, min_frac in VISUAL_INGREDIENT_HINTS:
        mask = cv2.inRange(hsv, lo, hi)
        # Morphological clean-up to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        frac = mask.sum() / 255 / total_px
        if frac >= min_frac:
            ingredients.add(name)

    return sorted(ingredients)


def detect_fridge_from_video(video_path: str, yolo_model) -> list:
    """
    Sample frames from a fridge video, aggregate detections across frames.
    Returns deduplicated ingredient list.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample ~6 evenly-spaced frames
    sample_at = [int(total_frames * i / 6) for i in range(6)]
    all_ingredients = set()

    for frame_idx in sample_at:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        found = detect_fridge_items(frame, yolo_model)
        all_ingredients.update(found)

    cap.release()
    return sorted(all_ingredients)


# ─── Recipe knowledge base ────────────────────────────────────────────────────
# Each recipe: name, required ingredients, optional, instructions, macros_per_serving
RECIPE_DB = [
    {
        "name": "Classic Omelette",
        "required": ["eggs"],
        "optional": ["cheese/lemon", "greens/cucumber", "tomato/pepper", "meat/deli"],
        "instructions": [
            "Beat 2-3 eggs with salt and pepper.",
            "Heat butter in a non-stick pan over medium heat.",
            "Pour in eggs, add fillings on one half.",
            "Fold and serve hot.",
        ],
        "time_min": 10,
        "macros": {"calories": 280, "protein_g": 18, "carbs_g": 2, "fat_g": 22},
        "tags": ["breakfast", "quick", "low-carb"],
    },
    {
        "name": "Veggie Stir-Fry",
        "required": ["greens/cucumber"],
        "optional": ["carrot", "broccoli", "tomato/pepper", "eggs", "meat/deli"],
        "instructions": [
            "Heat oil in a wok on high heat.",
            "Add hard vegetables (carrot, broccoli) first, stir 2 min.",
            "Add soft vegetables and sauces, stir 2 more min.",
            "Season with soy sauce, serve over rice.",
        ],
        "time_min": 15,
        "macros": {"calories": 180, "protein_g": 6, "carbs_g": 22, "fat_g": 8},
        "tags": ["vegan", "quick", "healthy"],
    },
    {
        "name": "Banana Smoothie",
        "required": ["banana"],
        "optional": ["dairy/eggs", "apple"],
        "instructions": [
            "Peel and slice banana.",
            "Add banana + milk/yogurt to blender.",
            "Blend 30 seconds until smooth.",
            "Add honey or fruit if desired.",
        ],
        "time_min": 5,
        "macros": {"calories": 220, "protein_g": 5, "carbs_g": 42, "fat_g": 3},
        "tags": ["breakfast", "quick", "no-cook"],
    },
    {
        "name": "Tomato & Egg Scramble",
        "required": ["eggs", "tomato/pepper"],
        "optional": ["greens/cucumber", "cheese/lemon"],
        "instructions": [
            "Dice tomatoes, beat eggs.",
            "Sauté tomatoes in oil 2 min.",
            "Pour in eggs, scramble gently.",
            "Season with salt, serve with bread.",
        ],
        "time_min": 10,
        "macros": {"calories": 240, "protein_g": 14, "carbs_g": 8, "fat_g": 16},
        "tags": ["breakfast", "quick"],
    },
    {
        "name": "Greek Salad",
        "required": ["tomato/pepper", "greens/cucumber"],
        "optional": ["cheese/lemon", "sauce/drink"],
        "instructions": [
            "Chop cucumber, tomato, olives.",
            "Crumble feta cheese on top.",
            "Drizzle olive oil + lemon.",
            "Toss and serve chilled.",
        ],
        "time_min": 8,
        "macros": {"calories": 160, "protein_g": 6, "carbs_g": 10, "fat_g": 12},
        "tags": ["no-cook", "healthy", "vegetarian"],
    },
    {
        "name": "Cheesy Broccoli",
        "required": ["broccoli", "cheese/lemon"],
        "optional": ["dairy/eggs", "meat/deli"],
        "instructions": [
            "Steam or microwave broccoli 3-4 min.",
            "Melt cheese sauce over top.",
            "Season with garlic salt.",
            "Serve as side or over rice.",
        ],
        "time_min": 12,
        "macros": {"calories": 210, "protein_g": 12, "carbs_g": 14, "fat_g": 13},
        "tags": ["vegetarian", "quick"],
    },
    {
        "name": "Carrot & Apple Slaw",
        "required": ["carrot", "apple"],
        "optional": ["greens/cucumber", "dairy/eggs"],
        "instructions": [
            "Grate carrots and apple.",
            "Mix with a yogurt/mayo dressing.",
            "Add raisins or nuts if available.",
            "Chill 10 min before serving.",
        ],
        "time_min": 10,
        "macros": {"calories": 140, "protein_g": 2, "carbs_g": 28, "fat_g": 4},
        "tags": ["no-cook", "healthy", "vegan"],
    },
    {
        "name": "Deli Wrap",
        "required": ["meat/deli", "bread"],
        "optional": ["greens/cucumber", "tomato/pepper", "cheese/lemon", "sauce/drink"],
        "instructions": [
            "Lay bread/tortilla flat.",
            "Layer deli meat, cheese, veggies.",
            "Add sauce, roll tightly.",
            "Slice in half and serve.",
        ],
        "time_min": 5,
        "macros": {"calories": 350, "protein_g": 22, "carbs_g": 30, "fat_g": 14},
        "tags": ["no-cook", "quick", "lunch"],
    },
    {
        "name": "Cheese Omelette Toast",
        "required": ["eggs", "cheese/lemon", "bread"],
        "optional": ["tomato/pepper", "meat/deli"],
        "instructions": [
            "Toast bread slices.",
            "Make a folded omelette with cheese.",
            "Place omelette on toast.",
            "Top with tomato slices if available.",
        ],
        "time_min": 12,
        "macros": {"calories": 420, "protein_g": 24, "carbs_g": 32, "fat_g": 22},
        "tags": ["breakfast", "quick"],
    },
    {
        "name": "Fruit Salad",
        "required": ["apple"],
        "optional": ["banana", "orange", "dairy/eggs"],
        "instructions": [
            "Peel and dice all fruits.",
            "Mix in a bowl with lemon juice.",
            "Sweeten with honey if desired.",
            "Serve chilled with yogurt.",
        ],
        "time_min": 8,
        "macros": {"calories": 120, "protein_g": 1, "carbs_g": 30, "fat_g": 0},
        "tags": ["no-cook", "vegan", "healthy"],
    },
    {
        "name": "Egg Fried Rice",
        "required": ["eggs"],
        "optional": ["carrot", "greens/cucumber", "meat/deli", "sauce/drink"],
        "instructions": [
            "Cook rice if needed (or use leftover).",
            "Scramble eggs in hot wok, push aside.",
            "Add vegetables, stir-fry 2 min.",
            "Add rice + soy sauce, toss everything together.",
        ],
        "time_min": 20,
        "macros": {"calories": 380, "protein_g": 14, "carbs_g": 52, "fat_g": 12},
        "tags": ["quick", "filling"],
    },
    {
        "name": "Banana Pancakes (2-ingredient)",
        "required": ["banana", "eggs"],
        "optional": ["dairy/eggs"],
        "instructions": [
            "Mash 1 ripe banana thoroughly.",
            "Mix in 2 beaten eggs.",
            "Cook small rounds in a buttered pan 2 min per side.",
            "Serve with honey or fruit.",
        ],
        "time_min": 12,
        "macros": {"calories": 200, "protein_g": 10, "carbs_g": 24, "fat_g": 8},
        "tags": ["breakfast", "gluten-free", "quick"],
    },
    {
        "name": "Quick Tomato Soup",
        "required": ["tomato/pepper"],
        "optional": ["dairy/eggs", "greens/cucumber", "bread"],
        "instructions": [
            "Blend ripe tomatoes with garlic and onion.",
            "Simmer in pot 10 min.",
            "Add cream or yogurt, season to taste.",
            "Serve with toast.",
        ],
        "time_min": 20,
        "macros": {"calories": 130, "protein_g": 3, "carbs_g": 18, "fat_g": 6},
        "tags": ["vegetarian", "warming"],
    },
    {
        "name": "Meat & Veggie Bowl",
        "required": ["meat/deli"],
        "optional": ["greens/cucumber", "tomato/pepper", "carrot", "cheese/lemon"],
        "instructions": [
            "Slice or heat deli meat / cook raw meat.",
            "Arrange over a bed of greens.",
            "Add any raw vegetables on the side.",
            "Drizzle dressing of choice.",
        ],
        "time_min": 10,
        "macros": {"calories": 320, "protein_g": 28, "carbs_g": 10, "fat_g": 18},
        "tags": ["high-protein", "low-carb"],
    },
    {
        "name": "Yogurt Parfait",
        "required": ["dairy/eggs"],
        "optional": ["banana", "apple", "greens/cucumber"],
        "instructions": [
            "Spoon yogurt into a glass.",
            "Layer with sliced fruit.",
            "Add granola or nuts if available.",
            "Drizzle honey on top.",
        ],
        "time_min": 5,
        "macros": {"calories": 200, "protein_g": 8, "carbs_g": 30, "fat_g": 5},
        "tags": ["breakfast", "no-cook", "quick"],
    },
]


def score_recipe(recipe: dict, available: set) -> float:
    """
    Score how well a recipe matches the available ingredients.
    Returns a float 0–1. Returns 0 if any required ingredient is missing.
    """
    required = set(recipe["required"])
    optional = set(recipe.get("optional", []))

    # Must have all required
    if not required.issubset(available):
        return 0.0

    # Bonus for each optional ingredient also available
    optional_hits = len(optional & available)
    total_optional = max(len(optional), 1)
    base = 1.0
    bonus = (optional_hits / total_optional) * 0.5
    return round(base + bonus, 3)


def suggest_recipes(ingredients: list, n_min=3, n_max=5) -> list:
    """
    Given a list of ingredient strings, return 3–5 best matching recipes.
    Each recipe dict includes a 'match_score' and 'missing' fields.
    """
    available = set(ingredients)
    scored = []

    for recipe in RECIPE_DB:
        s = score_recipe(recipe, available)
        if s > 0:
            r = dict(recipe)
            r["match_score"] = s
            r["available_ingredients"] = sorted(available & (set(r["required"]) | set(r.get("optional",[]))))
            scored.append(r)

    # Sort by score then by fewest required ingredients (simpler recipes first)
    scored.sort(key=lambda r: (-r["match_score"], len(r["required"])))

    # If we have fewer than n_min matches, include near-matches
    # (recipes missing only 1 ingredient)
    if len(scored) < n_min:
        for recipe in RECIPE_DB:
            if recipe in [s for s in scored]:
                continue
            required = set(recipe["required"])
            missing  = required - available
            if len(missing) == 1:
                r = dict(recipe)
                r["match_score"] = 0.5
                r["missing_ingredients"] = sorted(missing)
                r["available_ingredients"] = sorted(available & (required | set(r.get("optional",[]))))
                scored.append(r)

    scored = scored[:n_max]

    # Pad to at least n_min with generic suggestions
    generic = [
        {"name": "Simple Salad",
         "instructions": ["Toss whatever vegetables you have with olive oil and lemon."],
         "time_min": 5, "match_score": 0.3,
         "macros": {"calories":80,"protein_g":2,"carbs_g":8,"fat_g":5},
         "tags": ["no-cook","quick"], "available_ingredients": list(available)},
    ]
    while len(scored) < n_min:
        scored.append(generic[0])
        break

    return scored


def suggest_recipes_gemini(ingredients: list, api_key: str, n=5) -> Optional[str]:
    """
    Use Gemini to generate richer recipe suggestions.
    Falls back to None if API unavailable.
    """
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model  = genai.GenerativeModel("gemini-1.5-flash")
        items  = ", ".join(ingredients)
        prompt = (
            f"I found these items in my fridge: {items}. "
            f"Suggest {n} recipes I can make. For each give: "
            "recipe name, cook time, ingredients needed, 3-step instructions, "
            "and estimated calories. Be practical and realistic."
        )
        resp = model.generate_content(prompt)
        return resp.text
    except Exception as e:
        return None