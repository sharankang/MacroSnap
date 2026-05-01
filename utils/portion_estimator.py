"""
MacroSnap - Portion Estimator
Estimates grams of each food item from segmentation mask or bounding box geometry.

Key improvement over bbox-only: if a segmentation mask is available, we use
the actual mask pixel count (more accurate than full bbox area for irregular shapes).
"""

import numpy as np


# Standard dinner plate diameter in cm
PLATE_DIAMETER_CM = 26.0
PLATE_DIAMETER_PX_DEFAULT = 500  # fallback if no plate reference found

# Food density estimates (g/cm³) per category
FOOD_DENSITY = {
    "salad":     0.25,
    "soup":      1.00,
    "rice":      0.75,
    "pasta":     0.65,
    "meat":      0.85,
    "vegetable": 0.40,
    "dessert":   0.80,
    "bread":     0.45,
    "fried":     0.55,
    "default":   0.60,
}

# Approx height above plate (cm) per category — for volume estimate
FOOD_HEIGHT_CM = {
    "salad":     3.0,
    "soup":      4.0,
    "rice":      2.5,
    "pasta":     3.0,
    "meat":      2.5,
    "vegetable": 2.0,
    "dessert":   4.0,
    "bread":     3.5,
    "fried":     2.5,
    "default":   2.5,
}

FOOD_CATEGORY_MAP = {
    # Salads
    "caesar_salad": "salad", "greek_salad": "salad", "caprese_salad": "salad",
    "beet_salad": "salad", "seaweed_salad": "salad",
    # Soups
    "miso_soup": "soup", "pho": "soup", "french_onion_soup": "soup",
    "clam_chowder": "soup", "hot_and_sour_soup": "soup", "lobster_bisque": "soup",
    "ramen": "soup",
    # Rice/grain
    "fried_rice": "rice", "bibimbap": "rice", "paella": "rice", "risotto": "rice",
    # Pasta/noodles
    "spaghetti_bolognese": "pasta", "spaghetti_carbonara": "pasta",
    "lasagna": "pasta", "ravioli": "pasta", "gnocchi": "pasta", "pad_thai": "pasta",
    # Meat/fish
    "steak": "meat", "filet_mignon": "meat", "prime_rib": "meat",
    "chicken_wings": "meat", "chicken_curry": "meat", "pork_chop": "meat",
    "grilled_salmon": "meat", "peking_duck": "meat", "baby_back_ribs": "meat",
    "sashimi": "meat", "scallops": "meat", "mussels": "meat",
    # Desserts
    "cheesecake": "dessert", "chocolate_cake": "dessert", "tiramisu": "dessert",
    "ice_cream": "dessert", "donuts": "dessert", "waffles": "dessert",
    "pancakes": "dessert", "macarons": "dessert", "creme_brulee": "dessert",
    "cannoli": "dessert", "cup_cakes": "dessert", "baklava": "dessert",
    "panna_cotta": "dessert", "frozen_yogurt": "dessert",
    # Bread
    "garlic_bread": "bread", "bruschetta": "bread",
    # Vegetables/dips
    "edamame": "vegetable", "guacamole": "vegetable", "hummus": "vegetable",
    # Fried
    "french_fries": "fried", "onion_rings": "fried", "fried_calamari": "fried",
    "spring_rolls": "fried", "samosa": "fried", "falafel": "fried",
    "dumplings": "fried", "gyoza": "fried",
}


def get_food_density(food_label: str) -> float:
    category = FOOD_CATEGORY_MAP.get(food_label, "default")
    return FOOD_DENSITY.get(category, FOOD_DENSITY["default"])


def get_food_height(food_label: str) -> float:
    category = FOOD_CATEGORY_MAP.get(food_label, "default")
    return FOOD_HEIGHT_CM.get(category, FOOD_HEIGHT_CM["default"])


def estimate_plate_diameter_px(all_boxes: list) -> float:
    """
    Heuristic: the largest bounding box diagonal is approximately the plate diameter.
    """
    if not all_boxes:
        return PLATE_DIAMETER_PX_DEFAULT
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in all_boxes]
    largest_idx = int(np.argmax(areas))
    b = all_boxes[largest_idx]
    w = b[2] - b[0]
    h_box = b[3] - b[1]
    # Estimate diameter as mean of width and height of largest box
    return (w + h_box) / 2.0


def estimate_portion_grams(
    bbox: list,
    food_label: str,
    image_width: int,
    image_height: int,
    plate_diameter_px: float = None,
    all_boxes: list = None,
    mask: np.ndarray = None,   # FIX: accept mask for more accurate area
) -> float:
    """
    Estimate weight (grams) of a food item.

    Strategy:
      1. Get pixel area from mask (preferred) or bbox
      2. Convert px² → cm² using plate reference calibration
      3. Estimate volume = area × food height
      4. weight = volume × density

    Args:
        bbox            : [x1, y1, x2, y2]
        food_label      : food category string
        image_width     : full image width in px
        image_height    : full image height in px
        plate_diameter_px : plate size in px (optional, auto-estimated if omitted)
        all_boxes       : all detection bboxes for auto plate estimation
        mask            : binary segmentation mask (H×W uint8), more accurate than bbox

    Returns:
        estimated weight in grams, clamped to [25, 650]
    """
    # ── Pixel area ────────────────────────────────────────────────────────────
    if mask is not None and mask.sum() > 0:
        food_area_px = float(mask.sum())
    else:
        x1, y1, x2, y2 = bbox
        food_area_px = abs(x2 - x1) * abs(y2 - y1)

    # ── Plate calibration ─────────────────────────────────────────────────────
    if plate_diameter_px is None or plate_diameter_px <= 0:
        if all_boxes:
            plate_diameter_px = estimate_plate_diameter_px(all_boxes)
        else:
            plate_diameter_px = PLATE_DIAMETER_PX_DEFAULT

    px_per_cm  = plate_diameter_px / PLATE_DIAMETER_CM
    cm_per_px  = 1.0 / px_per_cm
    food_area_cm2 = food_area_px * (cm_per_px ** 2)

    # ── Volume → mass ─────────────────────────────────────────────────────────
    height_cm  = get_food_height(food_label)
    volume_cm3 = food_area_cm2 * height_cm
    density    = get_food_density(food_label)
    weight_g   = volume_cm3 * density

    return float(np.clip(weight_g, 25, 650))


def estimate_relative_portions(
    bboxes: list,
    labels: list,
    image_width: int,
    image_height: int,
    total_weight_g: float = 400.0,
) -> list:
    """
    Fallback: distribute total_weight_g proportionally to bbox areas.
    """
    areas = [abs((b[2]-b[0]) * (b[3]-b[1])) for b in bboxes]
    total_area = sum(areas) or 1.0
    return [round((a / total_area) * total_weight_g, 1) for a in areas]