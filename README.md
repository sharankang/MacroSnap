# 🍽️ MacroSnap

> Real-time nutritional estimation from food images using computer vision.

**MacroSnap** photographs your plate and returns a full macro breakdown — what's on the plate, estimated portion weights, and per-item + total calories, protein, carbs, and fat.

---

## Pipeline

```
Image / Webcam Frame
       ↓
YOLOv8-seg  →  detects + segments each food item
       ↓
Per-segment crop  →  EfficientNet-B0 classifies food type
       ↓
Bounding box geometry  →  estimates relative portion size (g)
       ↓
Nutrition DB lookup  →  maps food type + portion to macros
       ↓
Streamlit UI  →  annotated image + nutrition table + donut chart
```

---

## Setup

```bash
git clone <repo>
cd macrosnap
pip install -r requirements.txt
```

### Train the food classifier (required for full accuracy)

Open `train/train_classifier.ipynb` in Jupyter or Google Colab, run all cells.  
Saves `models/food_classifier.pt` (~20 MB).

YOLOv8 weights (`models/yolov8_seg.pt`) are auto-downloaded on first run if not present.

---

## Usage

### Streamlit UI (recommended)
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser, upload any food photo.

### CLI — single image
```bash
python inference.py --image path/to/food.jpg
python inference.py --image path/to/food.jpg --save result.jpg
```

### CLI — demo mode (uses bundled sample)
```bash
python inference.py --demo
```

### CLI — webcam
```bash
python inference.py --webcam
# Press 's' to snap + analyse, 'q' to quit
```

---

## Project Structure

```
macrosnap/
├── inference.py              ← main script evaluator runs
├── app.py                    ← Streamlit UI
├── models/
│   ├── yolov8_seg.pt         ← segmentation weights (auto-downloaded or fine-tuned)
│   └── food_classifier.pt    ← EfficientNet-B0 weights (train locally)
├── data/
│   ├── nutrition_db.json     ← local nutrition lookup (101 Food-101 categories)
│   └── sample_inputs/        ← test images
├── utils/
│   ├── portion_estimator.py  ← bounding box → grams
│   ├── nutrition_lookup.py   ← food label + grams → macros (local DB + USDA API fallback)
│   └── visualizer.py         ← annotated output rendering
├── train/
│   └── train_classifier.ipynb
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| Detection + Segmentation | YOLOv8n-seg (Ultralytics) |
| Food Classification | EfficientNet-B0 fine-tuned on Food-101 |
| Portion Estimation | Bounding box area + plate calibration |
| Nutrition Lookup | Local JSON (101 categories) + USDA FoodData Central API |
| Frontend | Streamlit |
| Extension | Gemini 1.5 Flash (recipe suggestions) |

---

## Datasets

- **Food-101** — 101 food categories, 1000 images each. Loaded via HuggingFace `datasets`.
- **USDA FoodData Central** — fallback nutrition API (free, no key required for demo).
- **Self-collected** — photograph your own meals, annotate with [Roboflow](https://roboflow.com), add to training set for bonus marks.

---

## Extension Features

| Feature | How to enable |
|---|---|
| Recipe suggestions | Enter Gemini API key in sidebar, tick "Recipe suggestions" |
| Meal history | Automatic — tracked in sidebar per session |
| Webcam snap | `python inference.py --webcam` |

---

## Expected Performance

| Metric | Value |
|---|---|
| Food-101 val accuracy (EfficientNet-B0) | ~82–85% |
| Inference time (CPU, 640px) | ~1–3s |
| Portion estimation error | ±25–35% (geometry-based, no depth sensor) |

---

## Report

See `report/MacroSnap_Report.pdf` for architecture diagrams, dataset analysis, evaluation results, and limitations discussion.
