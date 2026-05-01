"""
MacroSnap — Streamlit UI
========================
Run with:  streamlit run app.py
"""

import os
import sys
import time
import uuid
import tempfile
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from utils.portion_estimator import estimate_portion_grams, estimate_plate_diameter_px
from utils.nutrition_lookup  import get_nutrition, aggregate_totals
from utils.visualizer        import draw_detections_cv2, draw_nutrition_table_cv2, make_macro_donut
from utils import history_db

# ─── Configuration ───────────────────────────────────────────────────────────
# Groq key will be taken from UI sidebar

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MacroSnap: Plate & Fridge Scanner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state for interactive history
if "selected_history_id" not in st.session_state:
    st.session_state.selected_history_id = None

# ─── Dynamic CSS & Theme ─────────────────────────────────────────────────────
def get_theme_css(is_light_mode: bool) -> str:
    if is_light_mode:
        return """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');
          html, body, .stApp { background-color: #f8fafc; color: #1e293b; font-family: 'Inter', sans-serif; }
          h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: #0f172a !important; }
          
          .macro-card { background: #ffffff; border-radius: 16px; padding: 24px 16px; text-align: center; border: 1px solid #e2e8f0; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); transition: all 0.3s ease; }
          .macro-card:hover { transform: translateY(-4px); border-color: #38bdf8; box-shadow: 0 10px 15px -3px rgba(56, 189, 248, 0.2); }
          .macro-card .value { font-size: 2.2rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif; }
          .macro-card .label { font-size: 0.8rem; color: #64748b; margin-top: 6px; text-transform: uppercase; letter-spacing: 1.5px; }

          .food-row { background: #ffffff; border-radius: 12px; padding: 16px 20px; margin-bottom: 10px; border-left: 4px solid; border-top: 1px solid #e2e8f0; border-right: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0; box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1); }
          .section-title { font-family: 'Space Grotesk', sans-serif; font-size: 1rem; font-weight: 600; color: #0284c7; margin: 24px 0 16px 0; text-transform: uppercase; letter-spacing: 2px; }
          .aurora-text { background: linear-gradient(to right, #059669, #0284c7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; }
          
          [data-testid="stFileUploaderDropzone"] { background: #ffffff !important; border: 2px dashed #94a3b8 !important; border-radius: 16px !important; padding: 30px !important; transition: all 0.3s ease !important; }
          [data-testid="stFileUploaderDropzone"]:hover { background: #f1f5f9 !important; border-color: #38bdf8 !important; }
          [data-testid="stFileUploaderDropzone"] section { color: #334155 !important; }
          [data-testid="stFileUploaderDropzone"] button { background-color: #e0f2fe !important; color: #0284c7 !important; border: 1px solid #bae6fd !important; border-radius: 8px !important; font-weight: 600 !important; }
          [data-testid="stFileUploaderDropzone"] button:hover { background-color: #bae6fd !important; border-color: #38bdf8 !important; }
        </style>
        """
    else:
        return """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');
          html, body, .stApp { background-color: #090b10; color: #e2e8f0; font-family: 'Inter', sans-serif; }
          h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: #f8fafc !important; }
          
          .macro-card { background: rgba(19, 23, 34, 0.7); backdrop-filter: blur(12px); border-radius: 16px; padding: 24px 16px; text-align: center; border: 1px solid rgba(45, 212, 191, 0.15); box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1); transition: all 0.3s ease; }
          .macro-card:hover { transform: translateY(-4px); border-color: rgba(45, 212, 191, 0.4); box-shadow: 0 8px 40px rgba(45, 212, 191, 0.1); }
          .macro-card .value { font-size: 2.2rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif; }
          .macro-card .label { font-size: 0.8rem; color: #94a3b8; margin-top: 6px; text-transform: uppercase; letter-spacing: 1.5px; }

          .food-row { background: rgba(19, 23, 34, 0.5); backdrop-filter: blur(8px); border-radius: 12px; padding: 16px 20px; margin-bottom: 10px; border-left: 4px solid; transition: background 0.2s ease; }
          .food-row:hover { background: rgba(30, 41, 59, 0.8); }
          .section-title { font-family: 'Space Grotesk', sans-serif; font-size: 1rem; font-weight: 600; color: #38bdf8; margin: 24px 0 16px 0; text-transform: uppercase; letter-spacing: 2px; }
          .aurora-text { background: linear-gradient(to right, #34d399, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; }
          
          [data-testid="stFileUploaderDropzone"] { background: rgba(19, 23, 34, 0.6) !important; border: 2px dashed rgba(56, 189, 248, 0.4) !important; border-radius: 16px !important; padding: 30px !important; transition: all 0.3s ease !important; }
          [data-testid="stFileUploaderDropzone"]:hover { background: rgba(30, 41, 59, 0.8) !important; border-color: #38bdf8 !important; }
          [data-testid="stFileUploaderDropzone"] section { color: #e2e8f0 !important; }
          [data-testid="stFileUploaderDropzone"] button { background-color: rgba(56, 189, 248, 0.1) !important; color: #38bdf8 !important; border: 1px solid rgba(56, 189, 248, 0.4) !important; border-radius: 8px !important; font-weight: 600 !important; }
          [data-testid="stFileUploaderDropzone"] button:hover { background-color: rgba(56, 189, 248, 0.2) !important; border-color: #38bdf8 !important; }
        </style>
        """

# ─── Model cache ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading detection models…")
def load_models():
    from ultralytics import YOLO
    import torch
    import torchvision.models as models
    from torchvision import transforms
    from inference import FOOD101_CLASSES

    yolo_candidates = [
        os.path.join(ROOT, "models", "yolov8_seg.pt"),
        os.path.join(ROOT, "yolov8n-seg.pt"),
        os.path.join(ROOT, "models", "yolov8n-seg.pt"),
    ]
    yolo = None
    for path in yolo_candidates:
        if os.path.exists(path):
            yolo = YOLO(path)
            break
    if yolo is None:
        yolo = YOLO("yolov8n-seg.pt")

    clf_path    = os.path.join(ROOT, "models", "food_classifier.pt")
    num_classes = len(FOOD101_CLASSES)
    clf         = models.efficientnet_b0(weights=None)
    clf.classifier[1] = torch.nn.Linear(clf.classifier[1].in_features, num_classes)
    if os.path.exists(clf_path):
        clf.load_state_dict(
            torch.load(clf_path, map_location="cpu", weights_only=True)
        )
    clf.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return yolo, clf, transform

def run_inference(image_bgr, yolo, clf, transform, conf_thresh=0.05):
    from inference import run_pipeline
    return run_pipeline(
        image_bgr, yolo, clf, transform,
        conf_threshold=conf_thresh,
        use_classifier=True,
    )

# ─── Groq Integrations ───────────────────────────────────────────────────────
def get_groq_client(api_key: str):
    from groq import Groq
    if not api_key or api_key.startswith("gsk_your"):
        return None
    return Groq(api_key=api_key)

def suggest_recipe_groq(detected_foods: list, api_key: str) -> str:
    client = get_groq_client(api_key)
    if not client:
        return "Please configure your GROQ_API_KEY in your .env file to use this feature."
        
    try:
        foods_s = ", ".join(f.replace("_", " ") for f in detected_foods)
        prompt  = (
            f"I have these foods on my plate: {foods_s}. "
            "Give me: 1) A quick, creative meal name, 2) One simple recipe tip or variation I could try next time. "
            "Be concise — 3-4 sentences max. Keep it healthy and actionable."
        )
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=150
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Recipe suggestion unavailable: {e}"

def suggest_fridge_recipes_groq(ingredients: list, api_key: str, n: int = 5) -> str:
    client = get_groq_client(api_key)
    if not client:
        return None
    try:
        items_str = ", ".join(ingredients)
        prompt = (
            f"I found these items in my fridge: {items_str}. "
            f"Suggest {n} practical recipes I can make (or mostly make) with these. "
            "For each: name, cook time, key ingredients, 3-step instructions, "
            "estimated calories per serving. Number them 1 to 5."
        )
        chat = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.7,
        )
        return chat.choices[0].message.content
    except Exception as e:
        return None


# ─── Macro ring HTML ─────────────────────────────────────────────────────────
def macro_ring_html(protein_g, carbs_g, fat_g, total_kcal, is_light_mode):
    cal_p  = protein_g * 4
    cal_c  = carbs_g   * 4
    cal_f  = fat_g     * 9
    total  = cal_p + cal_c + cal_f or 1
    p_pct  = cal_p / total * 100
    c_pct  = cal_c / total * 100
    f_pct  = cal_f / total * 100

    circ   = 2 * 3.14159 * 50

    def seg(pct, colour, offset):
        dash = pct / 100 * circ
        return (f'<circle cx="60" cy="60" r="50" fill="none" stroke="{colour}" '
                f'stroke-width="14" stroke-dasharray="{dash:.1f} {circ:.1f}" '
                f'stroke-dashoffset="-{offset:.1f}" stroke-linecap="round" transform="rotate(-90 60 60)"/>')

    off_c = (p_pct / 100) * circ
    off_f = off_c + (c_pct / 100) * circ

    text_col = "#0f172a" if is_light_mode else "#f8fafc"
    bg_ring  = "rgba(0,0,0,0.05)" if is_light_mode else "rgba(255,255,255,0.05)"
    bg_box   = "rgba(255,255,255,0.5)" if is_light_mode else "rgba(19,23,34,0.5)"

    svg = f"""
    <svg width="130" height="130" viewBox="0 0 120 120">
      <circle cx="60" cy="60" r="50" fill="none" stroke="{bg_ring}" stroke-width="14"/>
      {seg(p_pct, "#34d399", 0)}
      {seg(c_pct, "#38bdf8", off_c)}
      {seg(f_pct, "#fb923c", off_f)}
      <text x="60" y="55" text-anchor="middle" fill="{text_col}" font-size="18" font-weight="700" font-family="Space Grotesk,sans-serif">{total_kcal:.0f}</text>
      <text x="60" y="72" text-anchor="middle" fill="#94a3b8" font-size="11">kcal</text>
    </svg>"""

    legend = f"""
    <div style="font-size:0.9rem; line-height:2.2; font-family:'Inter',sans-serif; margin-left: 20px;">
      <span style="color:#34d399; font-size:1.2rem;">●</span> Protein &nbsp;<b style="color:{text_col}">{protein_g:.0f}g</b> <span style="color:#64748b">({p_pct:.0f}%)</span><br>
      <span style="color:#38bdf8; font-size:1.2rem;">●</span> Carbs &nbsp;&nbsp;&nbsp;<b style="color:{text_col}">{carbs_g:.0f}g</b> <span style="color:#64748b">({c_pct:.0f}%)</span><br>
      <span style="color:#fb923c; font-size:1.2rem;">●</span> Fat &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b style="color:{text_col}">{fat_g:.0f}g</b> <span style="color:#64748b">({f_pct:.0f}%)</span>
    </div>"""
    return f'<div style="display:flex;align-items:center;justify-content:center;padding:20px;background:{bg_box};border-radius:16px;">{svg}{legend}</div>'

ITEM_COLOURS = ["#38bdf8","#34d399","#fb923c","#c084fc","#facc15","#60a5fa","#a3e635","#f43f5e","#2dd4bf","#818cf8","#f97316","#3b82f6"]

# ─── Render Analysis View ────────────────────────────────────────────────────
def render_analysis_view(is_light_mode, items, totals, display_image):
    col_img, col_stats = st.columns([1.1, 1], gap="large")

    with col_img:
        st.image(display_image, caption="Uploaded Plate", use_container_width=True)
        
        # Download logic
        if isinstance(display_image, np.ndarray):
            # It's an opencv/numpy image (from fallback)
            annotated_bgr = cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR)
            _, buffer = cv2.imencode('.jpg', annotated_bgr)
            st.download_button(
                "🖼️ Download Annotated Report Image",
                data=buffer.tobytes(),
                file_name="macrosnap_report.jpg",
                mime="image/jpeg",
                use_container_width=True
            )

    with col_stats:
        st.markdown('<div class="section-title">Total Macros</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        for col, val, label, colour in [
            (c1, f"{totals['calories']:.0f}",  "Kcal",    "#facc15"),
            (c2, f"{totals['protein_g']:.0f}g","Pro", "#34d399"),
            (c3, f"{totals['carbs_g']:.0f}g",  "Carb",   "#38bdf8"),
            (c4, f"{totals['fat_g']:.0f}g",    "Fat",     "#fb923c"),
        ]:
            with col:
                st.markdown(f"""
                <div class="macro-card">
                  <div class="value" style="color:{colour};">{val}</div>
                  <div class="label">{label}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-title">Macro Split</div>', unsafe_allow_html=True)
        ring = macro_ring_html(totals["protein_g"], totals["carbs_g"], totals["fat_g"], totals["calories"], is_light_mode)
        st.markdown(ring, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Per-Item Breakdown</div>', unsafe_allow_html=True)
        for i, item in enumerate(items):
            colour = ITEM_COLOURS[i % len(ITEM_COLOURS)]
            name   = item["food"].replace("_", " ").title()
            conf_bg = "rgba(0,0,0,0.05)" if is_light_mode else "rgba(255,255,255,0.05)"
            text_main = "#0f172a" if is_light_mode else "#cbd5e1"
            st.markdown(f"""
            <div class="food-row" style="border-color:{colour};">
              <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                <b style="color:{colour};font-size:1.05rem;font-family:'Space Grotesk',sans-serif;">{name}</b>
                <span style="font-size:0.8rem;color:#64748b;background:{conf_bg};padding:2px 8px;border-radius:12px;">{item.get('confidence',0):.0%} conf</span>
              </div>
              <div style="font-size:0.9rem;color:{text_main};display:flex;justify-content:space-between;">
                <span><b>{item['portion_g']:.0f}g</b></span>
                <span style="color:#facc15;font-weight:600;">{item['calories']:.0f} kcal</span>
                <span>P: {item['protein_g']:.0f}g · C: {item['carbs_g']:.0f}g · F: {item['fat_g']:.0f}g</span>
              </div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-title">Groq AI Insights</div>', unsafe_allow_html=True)
    if st.button("🍳 Generate Recipe Ideas from Plate"):
        groq_key = os.environ.get("GROQ_API_KEY", "")
        with st.spinner("Consulting Groq LLM..."):
            recipe_text = suggest_recipe_groq([it["food"] for it in items], groq_key)
            
        bg_color = "rgba(19, 23, 34, 0.7)" if not is_light_mode else "rgba(241, 245, 249, 1)"
        border_color = "#38bdf8"
        text_color = "#e2e8f0" if not is_light_mode else "#1e293b"
        
        st.markdown(f"""
        <div style="background:{bg_color}; border-left:4px solid {border_color}; padding:16px; border-radius:8px; color:{text_color}; font-size:1rem; margin-top:16px;">
            {recipe_text}
        </div>
        """, unsafe_allow_html=True)


# ─── Main UI ─────────────────────────────────────────────────────────────────
def main():
    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("<h2 class='aurora-text'>✨ MacroSnap<br><span style='font-size:1.2rem; color:#94a3b8;'>Plate & Fridge Scanner</span></h2>", unsafe_allow_html=True)
        st.caption("AI-Powered Nutrition Analysis")
        st.divider()

        st.markdown("**🎨 Theme**")
        is_light_mode = st.toggle("☀️ Light Mode", value=False)
        st.markdown(get_theme_css(is_light_mode), unsafe_allow_html=True)

        st.divider()
        st.markdown("**⚙️ Configuration**")
        conf_thresh = st.slider(
            "Detection Sensitivity", 0.01, 0.90, 0.05, 0.05,
            help="Lower = more detections (overlapping items included)"
        )
        
        st.divider()
        st.markdown("**📚 Interactive History**")
        if st.button("🗑️ Clear History"):
            history_db.clear_history()
            st.session_state.selected_history_id = None
            st.rerun()
            
        past_scans = history_db.get_history()
        if not past_scans:
            st.caption("No recent scans.")
        for entry in past_scans:
            bg_col = "rgba(0,0,0,0.05)" if is_light_mode else "rgba(255,255,255,0.05)"
            
            # Highlight selected
            if st.session_state.selected_history_id == entry["id"]:
                border = "border: 2px solid #38bdf8;"
            else:
                border = "border: 1px solid transparent;"
                
            st.markdown(f"<div style='font-size:0.8rem; padding:8px; background:{bg_col}; border-radius:8px; margin-bottom:4px; {border}'><b>{entry['time']}</b> — {entry['kcal']:.0f} kcal<br><span style='color:#94a3b8;'>{', '.join(entry['items'][:2])}</span></div>", unsafe_allow_html=True)
            if st.button(f"View #{entry['id']}", key=f"btn_hist_{entry['id']}", use_container_width=True):
                st.session_state.selected_history_id = entry["id"]
                st.rerun()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom: 32px; text-align: center;">
      <h1 style="font-size:3.5rem; margin:0; letter-spacing:-1px;">🍽️ <span class="aurora-text">MacroSnap</span></h1>
      <p style="color:#94a3b8; margin-top:8px; font-size:1.1rem;">
        Advanced AI Nutrition Analysis Platform
      </p>
    </div>
    """, unsafe_allow_html=True)

    tab_meal, tab_fridge = st.tabs(["🍽️ Analyze Meal Plate", "🧊 Fridge Scanner"])

    with tab_meal:
        # Check if showing history or new scan
        if st.session_state.selected_history_id is not None:
            st.info("🕒 Viewing past meal from history.")
            if st.button("← Scan New Plate"):
                st.session_state.selected_history_id = None
                st.rerun()
                
            # Load from history DB
            history_record = next((h for h in past_scans if h["id"] == st.session_state.selected_history_id), None)
            if history_record and history_record.get("image_path") and os.path.exists(history_record["image_path"]):
                img_bgr = cv2.imread(history_record["image_path"])
                annotated_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                # Render the history view exactly like a fresh analysis
                if history_record.get("raw_items") and history_record.get("totals"):
                    render_analysis_view(is_light_mode, history_record["raw_items"], history_record["totals"], annotated_rgb)
            else:
                st.error("Error: Could not find image or detailed data for this history record.")
        else:
            # Fresh scan UI
            uploaded_plate = st.file_uploader(
                "Drop your meal photo here",
                type=["jpg", "jpeg", "png", "webp"],
                key="plate_upload"
            )
            
            if uploaded_plate:
                pil_img   = Image.open(uploaded_plate).convert("RGB")
                img_np    = np.array(pil_img)
                image_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                
                groq_key = os.environ.get("GROQ_API_KEY", "")
                
                with st.spinner("Analyzing plate using Groq Vision AI..."):
                    # Save a temp image for Groq Vision
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                        pil_img.save(tmp.name)
                        tmp_path = tmp.name
                    
                    if groq_key:
                        from utils.groq_vision import analyze_plate_vision
                        vision_result = analyze_plate_vision(tmp_path, groq_key)
                        
                        if vision_result:
                            items = vision_result.get("items", [])
                            totals = vision_result.get("totals", {"calories": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0})
                            display_image = pil_img
                        else:
                            st.error("Groq Vision API failed. Falling back to local YOLO model...")
                            yolo, clf, transform = load_models()
                            items, totals, combined_bgr = run_inference(image_bgr, yolo, clf, transform, conf_thresh)
                            display_image = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)
                    else:
                        st.warning("No Groq API Key provided! Falling back to local YOLO model (less accurate).")
                        yolo, clf, transform = load_models()
                        items, totals, combined_bgr = run_inference(image_bgr, yolo, clf, transform, conf_thresh)
                        display_image = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)

                if not items:
                    st.warning("⚠️ No food items detected.")
                else:
                    # Save image and history
                    image_filename = f"scan_{uuid.uuid4().hex[:8]}.jpg"
                    image_path = os.path.join(history_db.IMAGES_DIR, image_filename)
                    if isinstance(display_image, np.ndarray):
                        cv2.imwrite(image_path, cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))
                    else:
                        display_image.save(image_path)
                    
                    history_db.add_history(
                        time.strftime("%b %d, %H:%M"),
                        totals["calories"],
                        [it["food"] for it in items],
                        image_path=image_path,
                        totals=totals,
                        raw_items=items
                    )

                    st.success(f"✅ Found **{len(items)} food item(s)**")
                    render_analysis_view(is_light_mode, items, totals, display_image)

    with tab_fridge:
        st.markdown("""
        <div style="background:rgba(56, 189, 248, 0.1); border-left:4px solid #38bdf8; padding:16px; border-radius:8px; margin-bottom:24px;">
            <b>🧊 Fridge Inventory & Recipes</b><br>
            Upload a photo or video of your open fridge. We'll identify the ingredients and suggest recipes!
        </div>
        """, unsafe_allow_html=True)
        
        fridge_file = st.file_uploader(
            "Drop fridge photo or video here",
            type=["jpg", "jpeg", "png", "webp", "mp4", "mov"],
            key="fridge_upload"
        )

        if fridge_file:
            is_video = fridge_file.name.lower().endswith((".mp4", ".mov"))
            groq_key = os.environ.get("GROQ_API_KEY", "")
            
            if is_video:
                st.error("Video processing for Groq Vision is not fully supported yet. Please upload an image.")
                return
                
            with st.spinner("Scanning fridge contents using Groq Vision AI..."):
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(fridge_file.read())
                    tmp_path = tmp.name
                
                pil_img = Image.open(tmp_path).convert("RGB")
                st.image(pil_img, caption="Uploaded Fridge", use_container_width=True)
                
                if groq_key:
                    from utils.groq_vision import analyze_fridge_vision
                    vision_result = analyze_fridge_vision(tmp_path, groq_key)
                    
                    if vision_result:
                        ingredients = vision_result.get("ingredients", [])
                        offline_recipes = vision_result.get("recipes", [])
                    else:
                        st.error("Groq Vision failed. Falling back to local YOLO model...")
                        yolo, _, _ = load_models()
                        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        from utils.fridge_scanner import detect_fridge_items
                        ingredients = detect_fridge_items(img_bgr, yolo)
                        offline_recipes = []
                else:
                    st.warning("No Groq API Key provided! Falling back to local YOLO model.")
                    yolo, _, _ = load_models()
                    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    from utils.fridge_scanner import detect_fridge_items
                    ingredients = detect_fridge_items(img_bgr, yolo)
                    offline_recipes = []

            st.markdown("### 🛒 Detected Ingredients")
            if not ingredients:
                st.warning("Could not clearly detect ingredients.")
            else:
                badges = "".join(f"<span style='display:inline-block;background:#e0f2fe;color:#0284c7;border:1px solid #bae6fd;border-radius:16px;padding:4px 12px;margin:4px;font-weight:600;'>{i.title()}</span>" for i in ingredients)
                st.markdown(badges, unsafe_allow_html=True)
                
                st.markdown("### 🍳 Recipe Suggestions")
                
                if groq_key and vision_result:
                    for r in offline_recipes:
                        st.markdown(f"**{r.get('name', 'Recipe')}**")
                        tags = r.get('tags', [])
                        tags_str = f"*{', '.join(tags)}*" if tags else ""
                        st.markdown(f"{tags_str} - {r.get('time_min', '?')} mins")
                        st.write("Steps:")
                        for step in r.get('instructions', []):
                            st.write(f"- {step}")
                        st.divider()
                else:
                    st.info("Falling back to offline recipes:")
                    from utils.fridge_scanner import suggest_recipes
                    offline_recipes = suggest_recipes(ingredients, n_min=3, n_max=5)
                    for r in offline_recipes:
                        st.markdown(f"**{r['name']}** (Match: {int(r['match_score']*100)}%)")
                        st.markdown(f"*{', '.join(r.get('tags', []))}* - {r.get('time_min', '?')} mins")
                        st.write("Steps:")
                        for step in r.get('instructions', []):
                            st.write(f"- {step}")
                        st.divider()

if __name__ == "__main__":
    main()