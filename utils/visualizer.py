"""
MacroSnap - Visualizer
Draws annotated masks, bounding boxes, labels, and macro overlays on images.
"""

import cv2
import numpy as np

# Colour palette — BGR for OpenCV
COLOURS_BGR = [
    (0, 200, 255), (0, 255, 128), (255, 100, 0), (200, 0, 255),
    (255, 200, 0), (0, 128, 255), (128, 255, 0), (255, 0, 128),
    (0, 255, 200), (100, 0, 255), (255, 128, 0), (0, 100, 255),
    (200, 255, 0), (255, 0, 200), (0, 255, 100), (128, 0, 255),
]


def draw_detections_cv2(
    image_np: np.ndarray,
    items: list,
    masks: list = None,
) -> np.ndarray:
    """
    Draw segmentation masks, bounding boxes, and macro labels on a BGR image.

    Args:
        image_np : H×W×3 BGR numpy array
        items    : list of nutrition dicts with 'bbox', 'food', 'calories', etc.
        masks    : list of binary H×W masks aligned with items (optional)

    Returns:
        annotated BGR numpy array
    """
    h, w = image_np.shape[:2]
    overlay = image_np.copy()
    label_canvas = image_np.copy()  # separate pass for labels on top

    for idx, item in enumerate(items):
        colour = COLOURS_BGR[idx % len(COLOURS_BGR)]
        bbox   = item.get("bbox")
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # ── Segmentation mask ─────────────────────────────────────────────
        if masks and idx < len(masks) and masks[idx] is not None:
            mask = masks[idx].astype(bool)
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(masks[idx].astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            coloured = np.zeros_like(image_np)
            coloured[mask] = colour
            # Soft blend: semi-transparent fill
            overlay = cv2.addWeighted(overlay, 1.0, coloured, 0.40, 0)
            # Mask contour
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, colour, 2)
        else:
            # Fallback: bounding box rectangle
            cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, 2)

    # ── Label pass (drawn on top of masks) ────────────────────────────────
    result = overlay.copy()
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_s    = max(0.42, min(0.60, w / 1400))
    font_s_sm = font_s * 0.82
    thick     = 1

    for idx, item in enumerate(items):
        colour = COLOURS_BGR[idx % len(COLOURS_BGR)]
        bbox   = item.get("bbox")
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]

        name      = item["food"].replace("_", " ").title()
        conf_str  = f"conf:{item.get('confidence', 0):.0%}"
        macro_str = (f"{item['calories']:.0f}kcal  "
                     f"P:{item['protein_g']:.0f}g  "
                     f"C:{item['carbs_g']:.0f}g  "
                     f"F:{item['fat_g']:.0f}g")

        (nw, nh), _ = cv2.getTextSize(name,      font, font_s,    thick)
        (mw, mh), _ = cv2.getTextSize(macro_str, font, font_s_sm, thick)
        (cw, ch), _ = cv2.getTextSize(conf_str,  font, font_s_sm, thick)

        box_w = max(nw, mw, cw) + 14
        box_h = nh + mh + ch + 20
        tx    = max(0, min(x1, w - box_w))
        ty    = max(0, y1 - box_h - 6)

        # Semi-transparent label background
        bg = result[ty:ty+box_h, tx:tx+box_w].copy()
        bg_dark = np.full_like(bg, 15)
        result[ty:ty+box_h, tx:tx+box_w] = cv2.addWeighted(bg, 0.2, bg_dark, 0.8, 0)
        # Coloured top bar
        cv2.rectangle(result, (tx, ty), (tx + box_w, ty + 3), colour, -1)

        dark = (10, 10, 10)
        cv2.putText(result, name,      (tx+6, ty+nh+6),         font, font_s,    (230,230,230), thick, cv2.LINE_AA)
        cv2.putText(result, macro_str, (tx+6, ty+nh+mh+12),     font, font_s_sm, (180,220,180), thick, cv2.LINE_AA)
        cv2.putText(result, conf_str,  (tx+6, ty+nh+mh+ch+18),  font, font_s_sm, (140,140,140), thick, cv2.LINE_AA)

    return result


def draw_nutrition_table_cv2(items: list, totals: dict, width: int = 580) -> np.ndarray:
    """Render a clean nutrition table as a BGR numpy image."""
    row_h    = 32
    header_h = 44
    padding  = 16
    n_rows   = len(items) + 2
    img_h    = header_h + n_rows * row_h + padding * 2
    img      = np.full((img_h, width, 3), 18, dtype=np.uint8)

    font  = cv2.FONT_HERSHEY_SIMPLEX
    fs    = 0.46
    th    = 1
    white = (230, 230, 230)
    grey  = (130, 130, 130)
    green = (80, 220, 120)
    cyan  = (200, 230, 255)

    headers = ["Food Item", "g", "kcal", "Prot", "Carb", "Fat"]
    col_x   = [14,          195, 248,   305,    370,    435]

    # Header bar
    cv2.rectangle(img, (0, 0), (width, header_h), (32, 34, 50), -1)
    cv2.putText(img, "MacroSnap — Nutrition Breakdown",
                (12, 29), font, 0.56, cyan, 1, cv2.LINE_AA)

    y = header_h + 20
    for col, hdr in zip(col_x, headers):
        cv2.putText(img, hdr, (col, y), font, fs, grey, th, cv2.LINE_AA)
    y += 6
    cv2.line(img, (8, y), (width - 8, y), (55, 55, 75), 1)

    for i, item in enumerate(items):
        y += row_h
        colour = COLOURS_BGR[i % len(COLOURS_BGR)]
        cv2.circle(img, (col_x[0] - 7, y - 7), 5, colour, -1)
        name = item["food"].replace("_", " ").title()[:24]
        vals = [name,
                f"{item['portion_g']:.0f}",
                f"{item['calories']:.0f}",
                f"{item['protein_g']:.0f}",
                f"{item['carbs_g']:.0f}",
                f"{item['fat_g']:.0f}"]
        for col, val in zip(col_x, vals):
            cv2.putText(img, val, (col, y), font, fs, white, th, cv2.LINE_AA)

    # Totals row
    y += 14
    cv2.line(img, (8, y), (width - 8, y), (75, 75, 95), 1)
    y += row_h - 4
    totals_vals = ["TOTAL", "", f"{totals['calories']:.0f}",
                   f"{totals['protein_g']:.0f}", f"{totals['carbs_g']:.0f}", f"{totals['fat_g']:.0f}"]
    for col, val in zip(col_x, totals_vals):
        cv2.putText(img, val, (col, y), font, fs, green, 1, cv2.LINE_AA)

    return img


def make_macro_donut(totals: dict, size: int = 240) -> np.ndarray:
    """Render a macro ratio donut chart as a BGR numpy image."""
    cal_p = totals.get("protein_g", 0) * 4
    cal_c = totals.get("carbs_g", 0)   * 4
    cal_f = totals.get("fat_g", 0)     * 9
    total_cal = cal_p + cal_c + cal_f or 1.0

    fractions = [cal_p / total_cal, cal_c / total_cal, cal_f / total_cal]
    colours   = [(80, 210, 120), (100, 170, 255), (255, 145, 60)]  # green, blue, orange (BGR)
    labels    = ["Protein", "Carbs", "Fat"]

    img = np.full((size, size, 3), 18, dtype=np.uint8)
    cx, cy   = size // 2, size // 2
    outer_r  = int(size * 0.42)
    inner_r  = int(size * 0.26)

    start_angle = -90.0
    for frac, colour in zip(fractions, colours):
        sweep     = frac * 360.0
        if sweep < 1:
            start_angle += sweep
            continue
        end_angle = start_angle + sweep
        n_pts     = max(3, int(abs(sweep)))
        angles    = np.linspace(np.radians(start_angle), np.radians(end_angle), n_pts)
        outer_pts = [(int(cx + outer_r * np.cos(a)), int(cy + outer_r * np.sin(a))) for a in angles]
        inner_pts = [(int(cx + inner_r * np.cos(a)), int(cy + inner_r * np.sin(a))) for a in reversed(angles)]
        pts       = np.array(outer_pts + inner_pts, dtype=np.int32)
        cv2.fillPoly(img, [pts], colour)
        start_angle = end_angle

    # Centre text
    font     = cv2.FONT_HERSHEY_SIMPLEX
    kcal_str = f"{totals.get('calories', 0):.0f}"
    tw, _    = cv2.getTextSize(kcal_str, font, 0.62, 1)[0]
    cv2.putText(img, kcal_str, (cx - tw // 2, cy + 5),  font, 0.62, (220,220,220), 1, cv2.LINE_AA)
    cv2.putText(img, "kcal",   (cx - 17, cy + 20), font, 0.36, (160,160,160), 1, cv2.LINE_AA)

    # Legend
    legend_y = size - 46
    for i, (label, colour, frac) in enumerate(zip(labels, colours, fractions)):
        lx = 8 + i * (size // 3)
        cv2.rectangle(img, (lx, legend_y), (lx+9, legend_y+9), colour, -1)
        cv2.putText(img, f"{label} {frac*100:.0f}%",
                    (lx + 13, legend_y + 9), font, 0.30, (175,175,175), 1, cv2.LINE_AA)

    return img


def stack_results(annotated_img: np.ndarray, table_img: np.ndarray, donut_img: np.ndarray) -> np.ndarray:
    """Combine annotated image + table + donut into a single display frame."""
    target_h = max(annotated_img.shape[0], table_img.shape[0] + donut_img.shape[0] + 8)

    # Scale annotated image
    scale  = target_h / annotated_img.shape[0]
    new_w  = int(annotated_img.shape[1] * scale)
    left   = cv2.resize(annotated_img, (new_w, target_h))

    # Right panel
    panel_w = max(table_img.shape[1], donut_img.shape[1])

    def pad_to_width(img, pw):
        if img.shape[1] < pw:
            pad = np.full((img.shape[0], pw - img.shape[1], 3), 18, dtype=np.uint8)
            return np.hstack([img, pad])
        return img[:, :pw]

    right_top = pad_to_width(table_img, panel_w)
    right_bot = pad_to_width(donut_img, panel_w)
    right     = np.vstack([right_top, right_bot])

    if right.shape[0] < target_h:
        pad   = np.full((target_h - right.shape[0], panel_w, 3), 18, dtype=np.uint8)
        right = np.vstack([right, pad])
    else:
        right = right[:target_h]

    return np.hstack([left, right])