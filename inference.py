"""
MacroSnap - inference.py  (v2 — dedup + fridge mode)
=====================================================
CLI:
    python inference.py --image meal.jpg
    python inference.py --image meal.jpg --save out.jpg
    python inference.py --fridge fridge.jpg
    python inference.py --webcam
"""

import argparse
import os
import sys
import time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from utils.portion_estimator import estimate_portion_grams, estimate_plate_diameter_px
from utils.nutrition_lookup  import get_nutrition, aggregate_totals
from utils.visualizer        import (
    draw_detections_cv2, draw_nutrition_table_cv2,
    make_macro_donut, stack_results,
)

# ─── Food-101 class list ──────────────────────────────────────────────────────
FOOD101_CLASSES = [
    "apple_pie","baby_back_ribs","baklava","beef_carpaccio","beef_tartare",
    "beet_salad","beignets","bibimbap","bread_pudding","breakfast_burrito",
    "bruschetta","caesar_salad","cannoli","caprese_salad","carrot_cake",
    "ceviche","cheesecake","cheese_plate","chicken_curry","chicken_quesadilla",
    "chicken_wings","chocolate_cake","chocolate_mousse","churros","clam_chowder",
    "club_sandwich","crab_cakes","creme_brulee","croque_madame","cup_cakes",
    "deviled_eggs","donuts","dumplings","edamame","eggs_benedict","escargots",
    "falafel","filet_mignon","fish_and_chips","foie_gras","french_fries",
    "french_onion_soup","french_toast","fried_calamari","fried_rice",
    "frozen_yogurt","garlic_bread","gnocchi","greek_salad",
    "grilled_cheese_sandwich","grilled_salmon","guacamole","gyoza","hamburger",
    "hot_and_sour_soup","hot_dog","huevos_rancheros","hummus","ice_cream",
    "lasagna","lobster_bisque","lobster_roll_sandwich","macaroni_and_cheese",
    "macarons","miso_soup","mussels","nachos","omelette","onion_rings",
    "oysters","pad_thai","paella","pancakes","panna_cotta","peking_duck",
    "pho","pizza","pork_chop","poutine","prime_rib","pulled_pork_sandwich",
    "ramen","ravioli","red_velvet_cake","risotto","samosa","sashimi",
    "scallops","seaweed_salad","shrimp_and_grits","spaghetti_bolognese",
    "spaghetti_carbonara","spring_rolls","steak","strawberry_shortcake",
    "sushi","tacos","takoyaki","tiramisu","tuna_tartare","waffles",
]

SKIP_LABELS = {
    "fork","knife","spoon","dining table","chair",
    "person","table","vase","refrigerator","oven",
}

YOLO_TO_FOOD = {
    "pizza":"pizza","sandwich":"club_sandwich","hot dog":"hot_dog",
    "donut":"donuts","cake":"chocolate_cake","apple":"apple_pie",
}

def yolo_label_to_food(yolo_label: str):
    mapped = YOLO_TO_FOOD.get(yolo_label.lower())
    if mapped:
        return mapped
    return yolo_label.lower().replace(" ","_")


# ─── IoU ─────────────────────────────────────────────────────────────────────
def iou(b1, b2):
    x1=max(b1[0],b2[0]); y1=max(b1[1],b2[1])
    x2=min(b1[2],b2[2]); y2=min(b1[3],b2[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    a1=(b1[2]-b1[0])*(b1[3]-b1[1]); a2=(b2[2]-b2[0])*(b2[3]-b2[1])
    return inter/(a1+a2-inter) if (a1+a2-inter)>0 else 0.0


# ─── Deduplication (core fix for repetitive detections) ──────────────────────
def deduplicate(boxes, masks, labels, confs, iou_thresh=0.40):
    """
    Greedy NMS: keep highest-confidence box, suppress everything
    with IoU > iou_thresh against it. Runs after YOLO's own NMS
    to catch duplicates the model still emits.
    """
    if not boxes:
        return boxes, masks, labels, confs
    order = sorted(range(len(confs)), key=lambda i: confs[i], reverse=True)
    keep, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        for j in order:
            if j!=i and j not in suppressed and iou(boxes[i],boxes[j])>iou_thresh:
                suppressed.add(j)
    return [boxes[i] for i in keep],[masks[i] for i in keep],\
           [labels[i] for i in keep],[confs[i] for i in keep]


# ─── Model loading ────────────────────────────────────────────────────────────
def load_yolo(weights_path=None):
    from ultralytics import YOLO
    for p in [weights_path,
              os.path.join(ROOT,"models","yolov8_seg.pt"),
              os.path.join(ROOT,"yolov8n-seg.pt"),
              os.path.join(ROOT,"models","yolov8n-seg.pt")]:
        if p and os.path.exists(p):
            print(f"[YOLO] {p}")
            return YOLO(p)
    print("[YOLO] downloading yolov8n-seg.pt …")
    return YOLO("yolov8n-seg.pt")


def load_classifier(weights_path=None):
    import torch, torchvision.models as models
    from torchvision import transforms
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, len(FOOD101_CLASSES))
    trained = False
    if weights_path and os.path.exists(weights_path):
        m.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        trained = True
        print(f"[Classifier] loaded {weights_path}")
    else:
        print("[Classifier] no weights — YOLO labels only")
    m.eval()
    tfm = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    return m, tfm, trained


# Minimum confidence for the classifier to override YOLO label
CLF_CONF_MIN = 0.35

def classify_crop(crop_bgr, model, transform, trained):
    import torch
    if not trained or crop_bgr is None or crop_bgr.size == 0:
        return None, 0.0
    try:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t = transform(rgb).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(model(t), dim=1)
            c, i = p.max(1)
        cf = float(c.item())
        return (FOOD101_CLASSES[i.item()], cf) if cf >= CLF_CONF_MIN else (None, 0.0)
    except Exception as e:
        return None, 0.0


# ─── Plate meal pipeline ──────────────────────────────────────────────────────
def run_pipeline(
    image_bgr, yolo_model, classifier=None, clf_transform=None,
    clf_trained=False, conf_threshold=0.25, iou_threshold=0.40,
    use_classifier=True, max_detections=7,
):
    h, w = image_bgr.shape[:2]

    results = yolo_model(image_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)

    raw_boxes, raw_masks, raw_labels, raw_confs = [], [], [], []
    for result in results:
        if result.boxes is None: continue
        for i, box in enumerate(result.boxes):
            lbl = result.names[int(box.cls[0])]
            if lbl.lower() in SKIP_LABELS: continue
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            mask_out = None
            if result.masks is not None:
                try:
                    md = result.masks.data
                    if i < md.shape[0]:
                        mask_out = cv2.resize(
                            md[i].cpu().numpy(),(w,h),
                            interpolation=cv2.INTER_NEAREST).astype(np.uint8)
                except: pass
            raw_boxes.append([x1,y1,x2,y2])
            raw_confs.append(float(box.conf[0]))
            raw_labels.append(lbl)
            raw_masks.append(mask_out)

    if not raw_boxes:
        return [], {"calories":0,"protein_g":0,"carbs_g":0,"fat_g":0}, image_bgr.copy()

    # ── dedup then cap ───────────────────────────────────────────────────────
    raw_boxes, raw_masks, raw_labels, raw_confs = deduplicate(
        raw_boxes, raw_masks, raw_labels, raw_confs, iou_thresh=iou_threshold
    )
    combined = sorted(zip(raw_confs,raw_boxes,raw_masks,raw_labels), reverse=True)[:max_detections]
    raw_confs, raw_boxes, raw_masks, raw_labels = (
        [c[0] for c in combined],[c[1] for c in combined],
        [c[2] for c in combined],[c[3] for c in combined],
    )

    plate_px = estimate_plate_diameter_px(raw_boxes)
    temp_items = {}

    for bbox, mask, yolo_label, conf in zip(raw_boxes, raw_masks, raw_labels, raw_confs):
        x1,y1,x2,y2 = [int(v) for v in bbox]
        crop = image_bgr[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
        food_label, cls_conf = classify_crop(crop, classifier, clf_transform, clf_trained)
        if food_label is None:
            food_label = yolo_label_to_food(yolo_label)
            cls_conf   = conf
        if food_label is None:
            continue  # skip unknowns — never hallucinate

        portion_g = estimate_portion_grams(
            bbox=[x1,y1,x2,y2], food_label=food_label,
            image_width=w, image_height=h,
            plate_diameter_px=plate_px, all_boxes=raw_boxes, mask=mask,
        )

        if food_label not in temp_items:
            temp_items[food_label] = {
                "food": food_label,
                "portion_g": portion_g,
                "bbox": [x1, y1, x2, y2],
                "confidence": cls_conf,
                "mask": mask
            }
        else:
            temp_items[food_label]["portion_g"] += portion_g
            temp_items[food_label]["confidence"] = max(temp_items[food_label]["confidence"], cls_conf)
            
            old_bbox = temp_items[food_label]["bbox"]
            temp_items[food_label]["bbox"] = [
                min(old_bbox[0], x1),
                min(old_bbox[1], y1),
                max(old_bbox[2], x2),
                max(old_bbox[3], y2)
            ]
            
            if mask is not None and temp_items[food_label]["mask"] is not None:
                temp_items[food_label]["mask"] = cv2.bitwise_or(temp_items[food_label]["mask"], mask)
            elif mask is not None:
                temp_items[food_label]["mask"] = mask

    items = []
    for food_label, data in temp_items.items():
        n = get_nutrition(food_label, data["portion_g"])
        n["bbox"] = data["bbox"]
        n["confidence"] = round(data["confidence"], 2)
        n["mask"] = data["mask"]
        items.append(n)

    totals   = aggregate_totals(items)
    ann      = draw_detections_cv2(image_bgr.copy(), items, [it.get("mask") for it in items])
    table    = draw_nutrition_table_cv2(items, totals)
    donut    = make_macro_donut(totals)
    combined_img = stack_results(ann, table, donut)

    for it in items: it.pop("mask", None)
    return items, totals, combined_img


# ─── Fridge pipeline (delegates to fridge_scanner) ───────────────────────────
def run_fridge_pipeline(image_bgr, yolo_model):
    from utils.fridge_scanner import detect_fridge_items
    return detect_fridge_items(image_bgr, yolo_model)


# ─── CLI ──────────────────────────────────────────────────────────────────────
def print_results(items, totals):
    print("\n"+"═"*62)
    print("  MacroSnap — Results")
    print("═"*62)
    for it in items:
        name = it["food"].replace("_"," ").title()[:27]
        print(f"  {name:<28} {it['portion_g']:>5.0f}g  {it['calories']:>6.1f}kcal")
    print("  "+"─"*58)
    print(f"  TOTAL  {totals['calories']:.0f}kcal  P:{totals['protein_g']:.0f}g  "
          f"C:{totals['carbs_g']:.0f}g  F:{totals['fat_g']:.0f}g")
    print("═"*62+"\n")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image",  type=str)
    g.add_argument("--fridge", type=str)
    g.add_argument("--webcam", action="store_true")
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()

    yolo = load_yolo(os.path.join(ROOT,"models","yolov8_seg.pt"))
    clf, tfm, trained = load_classifier(os.path.join(ROOT,"models","food_classifier.pt"))

    if args.fridge:
        img   = cv2.imread(args.fridge)
        items = run_fridge_pipeline(img, yolo)
        print("Fridge items:", items)
    elif args.image:
        img = cv2.imread(args.image)
        items, totals, out = run_pipeline(img, yolo, clf, tfm, trained, args.conf)
        print_results(items, totals)
        if args.save: cv2.imwrite(args.save, out)
        else:
            cv2.imshow("MacroSnap", out); cv2.waitKey(0); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()