"""
Wood Analysis & Furniture Recommendation System
Complete 4-Module Working Flow with Light Wood Theme (NO EMOJIS)
"""

import os, sys, tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.moisture_analyzer import analyze_surface_moisture

LEGACY_SPECIES_MODEL_PATH = PROJECT_ROOT / "models" / "species_svm_pipeline.joblib"
SURFACE_SPECIES_MODEL_PATH = PROJECT_ROOT / "models" / "provisional_surface_svm.joblib"
YOLO_MODEL_PATH    = PROJECT_ROOT / "runs" / "wood_defect_yolov8" / "exp1_yolov8n" / "weights" / "best.pt"
SURFACE_CONFIDENCE_THRESHOLD = 60.0

DEFECT_CLASSES = {
    0:"Quartzity",1:"Live_Knot",2:"Marrow",3:"Resin",
    4:"Dead_Knot",5:"Knot_with_crack",6:"Knot_missing",7:"Crack",
}
FURNITURE_CATEGORIES = [
    "Dining Table","Coffee Table","Chair / Seating","Bed Frame",
    "Cabinet / Wardrobe","Bookshelf / Shelving","Executive Desk","Decorative / Accent",
]
_PALETTE_BGR = [
    (139,195,74), (76,175,80), (3,169,244), (255,152,0),
    (244,67,54), (156,39,176), (158,158,158), (255,193,7)
]
DEFECT_SEV = {
    "Quartzity":"Minor","Live_Knot":"Moderate","Marrow":"Minor","Resin":"Moderate",
    "Dead_Knot":"Critical","Knot_with_crack":"Critical","Knot_missing":"Critical","Crack":"Critical",
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wood Analysis System",
    layout="wide"
)

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS FOR MODERN PREMIUM DASHBOARD THEME
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* 1. Global Background: Clean Enterprise Gray */
.stApp {
    background-color: #F8FAFC;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

/* 2. Main Container: Crisp White Card */
.block-container {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 3rem 4rem !important;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
    margin-top: 2rem;
    margin-bottom: 2rem;
    max-width: 1200px;
}

/* 3. Typography: Slate Colors for High Professionalism */
h1 {
    color: #0F172A !important;
    font-weight: 800 !important;
    font-size: 2.4rem !important;
    letter-spacing: -0.025em;
    margin-bottom: 0.5rem;
    text-align: center;
}
p {
    color: #475569;
    font-size: 1.1rem;
    text-align: center;
}

/* 4. Professional Section Headers */
.section-header {
    padding: 14px 24px;
    margin-top: 40px;
    margin-bottom: 24px;
    border-radius: 8px;
    color: white;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    border-left: 6px solid rgba(255, 255, 255, 0.3);
}
.section-header h3 { 
    margin: 0; 
    font-weight: 700; 
    color: #ffffff !important; 
    font-size: 1.25rem;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

/* Header Specific Corporate Colors */
.header-upload { background-color: #334155; } /* Slate Navy */
.header-mod1 { background-color: #2F855A; } /* Forest Green (Species) */
.header-moisture { background-color: #0E7490; } /* Slate Teal (Moisture Analysis) */
.header-mod2 { background-color: #9B2C2C; } /* Deep Crimson (Defects) */
.header-mod3 { background-color: #2B6CB0; } /* Corporate Blue (Math/Scoring) */
.header-mod4 { background-color: #9C4221; } /* Warm Oak/Burnt Orange (Furniture) */

/* 5. Clean Metric Boxes */
.metric-box {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px; 
    padding: 24px;
    text-align: center;
    box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.02);
}

/* 6. Clean Deduction rows for the Ledger */
.deduction-row {
    display: flex; justify-content: space-between;
    padding: 12px 0; 
    border-bottom: 1px solid #F1F5F9;
    font-weight: 600;
    color: #334155;
}

/* 7. Professional Primary Button */
div[data-testid="stButton"] > button[kind="primary"] {
    background-color: #0F172A;
    border: none;
    color: #ffffff !important;
    font-weight: 600;
    font-size: 1.05rem;
    padding: 0.75rem 2.5rem;
    border-radius: 8px;
    transition: all 0.2s ease;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    background-color: #334155;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
}

div[data-testid="stButton"] > button[kind="primary"] * {
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def _load_svm(path):
    import joblib
    try: return joblib.load(path), None
    except Exception as e: return None, str(e)

@st.cache_resource(show_spinner=False)
def _load_yolo(path):
    from ultralytics import YOLO
    try: return YOLO(path), None
    except Exception as e: return None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def decode_image(f):
    try:
        arr = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return (None, "Cannot decode image") if img is None else (img, None)
    except Exception as e: return None, str(e)
    finally: f.seek(0)

def run_species(img_bgr, surface_model, legacy_svm):
    from PIL import Image
    from scripts.train_provisional_surface_svm import extract_features_from_image
    from src.species_classifier import WoodSpeciesClassifier

    diagnostic_result = WoodSpeciesClassifier(legacy_svm).predict(img_bgr)
    rgb_image = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    features = extract_features_from_image(rgb_image).reshape(1, -1)
    # Obtain class probabilities – fallback if not available
    if hasattr(surface_model, "predict_proba"):
        probabilities = surface_model.predict_proba(features)[0]
    else:
        scores = surface_model.decision_function(features)
        if scores.ndim > 1:
            scores = scores[0]
        exp_scores = np.exp(scores - np.max(scores))
        probabilities = exp_scores / exp_scores.sum()
    ranked_indices = np.argsort(probabilities)[::-1]
    classes = [str(label).lower() for label in surface_model.classes_]
    top_index, runner_up_index = ranked_indices[:2]
    confidence_percent = float(probabilities[top_index] * 100.0)
    runner_up_confidence_percent = float(probabilities[runner_up_index] * 100.0)
    species = classes[top_index]
    is_uncertain = confidence_percent < SURFACE_CONFIDENCE_THRESHOLD

    if is_uncertain:
        uncertainty_title = "Uncertain Surface Classification"
        uncertainty_message = (
            f"The surface-image model's strongest match is **{species.capitalize()}** "
            f"at {confidence_percent:.1f}%, below the {SURFACE_CONFIDENCE_THRESHOLD:.0f}% "
            "reliability threshold. Treat this as inconclusive and verify the wood type."
        )
    else:
        uncertainty_title = None
        uncertainty_message = None

    return {
        "species": species,
        "confidence_percent": confidence_percent,
        "runner_up_species": classes[runner_up_index],
        "runner_up_confidence_percent": runner_up_confidence_percent,
        "decision_scores": dict(zip(classes, surface_model.decision_function(features)[0].tolist())),
        "calibrated_probabilities": {
            species_name: float(probability * 100.0)
            for species_name, probability in zip(classes, probabilities)
        },
        "texture_features": diagnostic_result["texture_features"],
        "texture_diagnostics": diagnostic_result["texture_diagnostics"],
        "gray_img": diagnostic_result["gray_img"],
        "is_uncertain": is_uncertain,
        "uncertainty_title": uncertainty_title,
        "uncertainty_message": uncertainty_message,
        "model_source": "provisional surface-image SVM",
    }

def run_yolo(img_bgr, model, conf=0.25, iou=0.45):
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    try: res = model.predict(source=img_bgr, conf=conf, iou=iou, imgsz=640, device=dev, verbose=False, save=False)
    except: res = model.predict(source=img_bgr, conf=conf, iou=iou, imgsz=640, device="cpu", verbose=False, save=False)
    first = res[0]; dets = []; ann = img_bgr.copy()
    if first.boxes is not None and len(first.boxes) > 0:
        for i in range(len(first.boxes)):
            cid = int(first.boxes.cls[i].item())
            cv_ = float(first.boxes.conf[i].item())
            cn  = DEFECT_CLASSES.get(cid, f"Class_{cid}")
            xyxy = first.boxes.xyxy[i].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            dets.append({
                "class_name": cn, "confidence_percent": round(cv_*100, 2),
                "bbox_pixel": {"xmin":x1, "ymin":y1, "xmax":x2, "ymax":y2, "width":x2-x1, "height":y2-y1}
            })
            col = _PALETTE_BGR[cid % len(_PALETTE_BGR)]
            cv2.rectangle(ann, (x1, y1), (x2, y2), col, 2)
            lbl = f"{cn.replace('_',' ')} {cv_*100:.0f}%"
            cv2.putText(ann, lbl, (x1+2, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(ann, lbl, (x1+2, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return dets, ann

def run_quality(dets, w, h, tex, sp):
    from src.quality_assessment import WoodQualityAssessor
    return WoodQualityAssessor().assess_wood_quality(
        detections=dets, img_width=w, img_height=h, texture_features=tex, species_name=sp)

def run_recommend(qa, sp, target=None):
    from src.furniture_recommendation import FurnitureRecommender
    r = FurnitureRecommender(); wrapped = {"quality_assessment": qa}
    if target:
        return r.evaluate_target(target, wrapped, species_name=sp)
    return r.recommend_top3(wrapped, species_name=sp)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

# ─── RICH HERO BANNER ─────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #2C3E50 0%, #1e293b 100%); padding: 50px 30px; border-radius: 16px; text-align: center; color: white; margin-bottom: 30px; box-shadow: 0 15px 30px rgba(0,0,0,0.15); position: relative; overflow: hidden;">
<div style="position: absolute; top: -50px; right: -50px; width: 200px; height: 200px; border-radius: 50%; background: rgba(255,255,255,0.05);"></div>
<div style="position: absolute; bottom: -50px; left: -50px; width: 150px; height: 150px; border-radius: 50%; background: rgba(255,255,255,0.05);"></div>
<div style="color: #ffffff; font-size: 2.1rem; font-weight: 900; letter-spacing: -0.5px; margin: 0; padding: 0; line-height: 1.3;">Automated Texture Analysis, Wood Defect Detection, Grading, and Furniture Recommendation</div>
<div style="color: #e2e8f0; font-size: 1.25rem; margin-top: 15px; font-weight: 500;">Automated AI Defect Detection & Structural Grading for Industry 4.0</div>
</div>
""", unsafe_allow_html=True)

# ─── FEATURE CARDS (To fill empty space beautifully) ──────────────────────────
fc1, fc2, fc3 = st.columns(3)
with fc1:
    st.markdown("""
    <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px; text-align: center; height: 100%; box-shadow: 0 4px 6px rgba(0,0,0,0.02);">
        <h4 style="color: #2F855A; margin: 0 0 10px 0;">🌲 Texture Analysis</h4>
        <p style="color: #64748B; font-size: 0.95rem; margin: 0;">SVM Species Classification via GLCM & LBP mathematical grain mapping.</p>
    </div>
    """, unsafe_allow_html=True)
with fc2:
    st.markdown("""
    <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px; text-align: center; height: 100%; box-shadow: 0 4px 6px rgba(0,0,0,0.02);">
        <h4 style="color: #9B2C2C; margin: 0 0 10px 0;">🎯 YOLOv8 Detection</h4>
        <p style="color: #64748B; font-size: 0.95rem; margin: 0;">Real-time deep learning identification of 8 critical surface defect classes.</p>
    </div>
    """, unsafe_allow_html=True)
with fc3:
    st.markdown("""
    <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px; text-align: center; height: 100%; box-shadow: 0 4px 6px rgba(0,0,0,0.02);">
        <h4 style="color: #2B6CB0; margin: 0 0 10px 0;">⚙️ Algorithmic Ledger</h4>
        <p style="color: #64748B; font-size: 0.95rem; margin: 0;">Deterministic 100-point penalty grading based on geometric defect severity.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)




# ─── SECTION 1: UPLOAD ────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header header-upload"><h3>Section 1 — Upload Wood Image</h3>
</div>
""", unsafe_allow_html=True)
st.write("Select a JPG, JPEG, or PNG photograph of a wood plank or board surface")

col_up, col_sample = st.columns([1.6, 1.4])
with col_up:
    st.caption("Upload photograph:")
    uploaded = st.file_uploader("Upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
with col_sample:
    st.caption("Or test with existing project image:")
    sample_options = [
        "None",
        "Oak Plank (oak.jpg)",
        "Pine Board (pine.jpg)",
        "Dark Grain Board (wood_001.jpg)",
        "Walnut Sample (walnut.jpg)",
        "Sheesham Sample (sheesham.jpg)"
    ]
    sample_choice = st.selectbox("Test Samples", sample_options, index=0, label_visibility="collapsed")

sample_map = {
    "Oak Plank (oak.jpg)": PROJECT_ROOT / "data" / "external_validation" / "oak.jpg",
    "Pine Board (pine.jpg)": PROJECT_ROOT / "data" / "external_validation" / "pine.jpg",
    "Dark Grain Board (wood_001.jpg)": PROJECT_ROOT / "data" / "sample_images" / "wood_001.jpg",
    "Walnut Sample (walnut.jpg)": PROJECT_ROOT / "data" / "external_validation" / "walnut.jpg",
    "Sheesham Sample (sheesham.jpg)": PROJECT_ROOT / "data" / "external_validation" / "sheesham.jpg",
}

active_file_name = None
active_img_bgr = None

if uploaded is not None:
    active_file_name = uploaded.name
    uploaded.seek(0)
    active_img_bgr, err = decode_image(uploaded)
elif sample_choice != "None" and sample_choice in sample_map:
    sample_path = sample_map[sample_choice]
    if sample_path.exists():
        active_file_name = sample_choice
        active_img_bgr = cv2.imread(str(sample_path))

if active_img_bgr is None:
    st.info("Upload a wood image to analyze moisture.")
    st.session_state.pop("analysis_cache", None)
    st.session_state.pop("analyzed_file_name", None)
else:
    btn_col1, btn_col2, _ = st.columns([1.5, 1.5, 3])
    with btn_col1:
        reanalyze = st.button("Run Full Inspection", type="primary")
    with btn_col2:
        if st.button("🔄 Analyze Another Image"):
            st.session_state.clear()
            st.rerun()

    needs_run = reanalyze or (st.session_state.get("analyzed_file_name") != active_file_name) or ("analysis_cache" not in st.session_state)

    if needs_run:
        progress_bar = st.progress(0, text="Analyzing image...")
        img_bgr = active_img_bgr
        img_h, img_w = img_bgr.shape[:2]

        progress_bar.progress(20, text="Analyzing image... Loading AI Models")
        surface_model, e1 = _load_svm(str(SURFACE_SPECIES_MODEL_PATH))
        legacy_svm_model, e_legacy = _load_svm(str(LEGACY_SPECIES_MODEL_PATH))
        yolo_model, e2 = _load_yolo(str(YOLO_MODEL_PATH))

        if surface_model is None:
            st.error(f"Surface-image species model could not be loaded: {e1}")
            st.stop()
        if legacy_svm_model is None:
            st.error(f"Texture diagnostics model could not be loaded: {e_legacy}")
            st.stop()

        progress_bar.progress(40, text="Analyzing image... Module 1: Preprocessing & Species Classification")
        r1 = run_species(img_bgr, surface_model, legacy_svm_model)

        progress_bar.progress(60, text="Analyzing image... Moisture & Surface Condition Analysis")
        moisture_res = analyze_surface_moisture(img_bgr)

        progress_bar.progress(75, text="Analyzing image... Module 2: Defect Detection (YOLOv8)")
        dets, ann_bgr = run_yolo(img_bgr, yolo_model)

        progress_bar.progress(90, text="Analyzing image... Module 3 & 4: Visual Quality Scoring")
        qa = run_quality(dets, img_w, img_h, r1["texture_features"], r1["species"])
        rec_a = run_recommend(qa, r1["species"])

        progress_bar.progress(100, text="Analysis Complete!")
        progress_bar.empty()

        st.session_state["analyzed_file_name"] = active_file_name
        st.session_state["analysis_cache"] = {
            "img_bgr": img_bgr,
            "img_h": img_h,
            "img_w": img_w,
            "r1": r1,
            "moisture_res": moisture_res,
            "dets": dets,
            "ann_bgr": ann_bgr,
            "qa": qa,
            "rec_a": rec_a,
        }

if "analysis_cache" in st.session_state:
    cache = st.session_state["analysis_cache"]
    img_bgr = cache["img_bgr"]
    img_h, img_w = cache["img_h"], cache["img_w"]
    r1 = cache["r1"]
    moisture_res = cache["moisture_res"]
    dets = cache["dets"]
    ann_bgr = cache["ann_bgr"]
    qa = cache["qa"]
    rec_a = cache["rec_a"]

    sp_name = r1["species"]
    tex = r1["texture_features"]
    dec_scores = r1["decision_scores"]
    gray_img = r1["gray_img"]
    conf_pct = r1.get("confidence_percent", 0.0)
    is_unc = r1.get("is_uncertain", False)
    unc_title = r1.get("uncertainty_title", "Classification Uncertainty")
    unc_msg = r1.get("uncertainty_message", "")
    calib_probs = r1.get("calibrated_probabilities", {})

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 1: PREPROCESSING & SPECIES
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header header-mod1"><h3>Module 1 — Preprocessing & Species Classification</h3>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 1.5])
    with c1:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="1. Original Image", use_container_width=True)
    with c2:
        st.image(gray_img, caption="2. Preprocessed (Grayscale, Bilateral Filter)", use_container_width=True)
    with c3:
        if is_unc:
            st.error("**Uncertain — cannot identify reliably**")
            st.caption(f"Suggested Species: {sp_name.capitalize()} (Confidence: {conf_pct:.1f}%)")
            if r1.get("runner_up_species"):
                st.caption(f"Competing Candidate: **{r1['runner_up_species'].capitalize()}** ({r1.get('runner_up_confidence_percent', 0.0):.1f}%)")
        else:
            st.success(f"**Identified Species (tentative):** {sp_name.capitalize()} ({conf_pct:.1f}%)")

        st.write("**GLCM + LBP Texture Diagnostics:**")
        st.write(f"- **Grain Contrast:** {tex.get('grain_contrast_descriptor', 'N/A')} (Contrast: {tex.get('contrast_val', 'N/A')})")
        st.write(f"- **Surface Uniformity:** {tex.get('surface_uniformity_descriptor', 'N/A')}")
        st.write(f"- **Micro-Texture Entropy:** {tex.get('entropy_bits', 'N/A')} bits")

        if calib_probs:
            st.write("**Calibrated Confidence Distribution:**")
            df_probs = pd.DataFrame(list(calib_probs.items()), columns=["Species", "Confidence %"]).set_index("Species")
            st.bar_chart(df_probs, color="#606c38", height=160)

        if is_unc and unc_msg:
            with st.expander(f"⚠️ {unc_title}", expanded=True):
                st.markdown(unc_msg)

    # ──────────────────────────────────────────────────────────────────────────
    # MOISTURE & SURFACE CONDITION ANALYSIS (Dedicated Module)
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header header-moisture"><h3>Module 1B — Moisture & Surface Condition Analysis</h3>
    </div>
    """, unsafe_allow_html=True)

    m_cond = moisture_res.get("visual_condition", "Uncertain")
    m_range = moisture_res.get("estimated_range", "Indeterminate")
    m_chars = moisture_res.get("characteristics", [])
    m_recom = moisture_res.get("recommendation", "")
    m_metrics = moisture_res.get("metrics", {})

    badge_colors = {
        "Apparently Dry": ("#2F855A", "#F0FFF4", "#9AE6B4"),
        "Visible Dampness": ("#0E7490", "#ECFEFF", "#A5F3FC"),
        "Water Staining": ("#B45309", "#FFFBEB", "#FDE68A"),
        "Uncertain": ("#475569", "#F8FAFC", "#CBD5E1")
    }
    b_text, b_bg, b_border = badge_colors.get(m_cond, ("#475569", "#F8FAFC", "#CBD5E1"))

    # Top 3 responsive metric cards
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(f"""
        <div class="metric-box" style="border-top: 4px solid {b_text};">
            <div style="font-size:13px; color:#64748B; font-weight:700; text-transform:uppercase;">Visual Condition</div>
            <div style="font-size:24px; color:{b_text}; font-weight:800; margin: 8px 0;">{m_cond}</div>
            <div style="font-size:12px; color:#64748B;">Optical Surface Heuristic</div>
        </div>
        """, unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""
        <div class="metric-box" style="border-top: 4px solid #2B6CB0;">
            <div style="font-size:13px; color:#64748B; font-weight:700; text-transform:uppercase;">Estimated Moisture</div>
            <div style="font-size:18px; color:#1E293B; font-weight:800; margin: 10px 0;">{m_range}</div>
            <div style="font-size:12px; color:#64748B;">Experimental Visual Estimate</div>
        </div>
        """, unsafe_allow_html=True)
    with mc3:
        manual_val = st.session_state.get("manual_moisture_pct", 0)
        act_display = f"{manual_val}%" if manual_val > 0 else "Not measured"
        act_sub = "Physical Meter Reading" if manual_val > 0 else "Moisture meter verification recommended"
        act_color = "#2F855A" if manual_val > 0 else "#64748B"
        st.markdown(f"""
        <div class="metric-box" style="border-top: 4px solid {act_color};">
            <div style="font-size:13px; color:#64748B; font-weight:700; text-transform:uppercase;">Actual Moisture Content</div>
            <div style="font-size:24px; color:{act_color}; font-weight:800; margin: 8px 0;">{act_display}</div>
            <div style="font-size:12px; color:#64748B;">{act_sub}</div>
        </div>
        """, unsafe_allow_html=True)

    # Explanation and recommendation cards
    st.markdown("<br>", unsafe_allow_html=True)
    d_col1, d_col2 = st.columns([1.5, 1.5])
    with d_col1:
        st.markdown('<div style="background-color:#ffffff; border:1px solid #E2E8F0; border-radius:10px; padding:18px; box-shadow:0 2px 4px rgba(0,0,0,0.02); height: 100%;">', unsafe_allow_html=True)
        st.markdown("<strong style='font-size:15px; color:#0F172A;'>Detected Visual Characteristics:</strong>", unsafe_allow_html=True)
        for char in m_chars:
            st.markdown(f"<p style='font-size:13.5px; color:#334155; margin:6px 0; text-align:left;'>• {char}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with d_col2:
        st.markdown(f'<div style="background-color:#F8FAFC; border-left: 4px solid {b_text}; border-radius:8px; padding:18px; border-top:1px solid #E2E8F0; border-right:1px solid #E2E8F0; border-bottom:1px solid #E2E8F0; height: 100%;">', unsafe_allow_html=True)
        st.markdown("<strong style='font-size:15px; color:#0F172A;'>Technical Recommendation:</strong>", unsafe_allow_html=True)
        st.markdown(f"<p style='font-size:13.5px; color:#334155; margin-top:8px; line-height:1.5; text-align:left;'>{m_recom}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Interactive physical meter reading input
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("🛠️ Handheld Moisture Meter Verification (Optional)", expanded=(manual_val > 0)):
        st.caption("Verify or record physical wood moisture content measured using a handheld pin or pinless electrical meter.")
        input_col1, input_col2 = st.columns([2, 1])
        with input_col1:
            entered_meter = st.number_input(
                "Wood Moisture Meter Reading (%)",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("manual_moisture_pct", 0)),
                step=1,
                help="Enter measured moisture percentage (0 = unmeasured). Typical dry indoor target is 8%–12%."
            )
            if entered_meter != st.session_state.get("manual_moisture_pct", 0):
                st.session_state["manual_moisture_pct"] = entered_meter
                st.rerun()
        with input_col2:
            st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
            if entered_meter > 0:
                st.success(f"Recorded: **{entered_meter}%**")
            else:
                st.caption("No physical reading entered (leave at 0% if unmeasured).")

    st.caption("Scientific Notice: Photographs cannot detect internal cellular water content. The condition and estimated range above are optical surface heuristics. No trained moisture neural network exists for this task. Measured moisture requires a calibrated handheld meter.")

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 2: DEFECT DETECTION
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header header-mod2"><h3>Module 2 — Defect Detection (YOLOv8)</h3>
    </div>
    """, unsafe_allow_html=True)

    c4, c5 = st.columns([2, 1.5])
    with c4:
        st.image(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB), caption="YOLOv8n Bounding Box Annotations", use_container_width=True)
    with c5:
        if not dets:
            st.success("Excellent! No surface defects were detected.")
        else:
            st.error(f"Detected **{len(dets)}** defect(s) on the surface.")

            df_dets = []
            for d in dets:
                nm = d["class_name"].replace("_", " ")
                sev = DEFECT_SEV.get(d["class_name"], "Minor")
                conf = f"{d['confidence_percent']:.1f}%"
                df_dets.append({"Defect": nm, "Severity": sev, "Confidence": conf})
            st.dataframe(pd.DataFrame(df_dets), use_container_width=True)


    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 3: QUALITY ASSESSMENT
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header header-mod3"><h3>Module 3 — Visual Quality Scoring</h3>
    </div>
    """, unsafe_allow_html=True)

    score = qa["quality_score"]
    grade = qa["visual_grade"]
    ds = qa.get("defect_summary", {})
    bk = qa.get("scoring_breakdown", {})
    union_pct = ds.get("normalized_bbox_union_area_percent", 0.0)

    c6, c7, c8 = st.columns([1, 1.5, 1])
    with c6:
        st.markdown(f"""
        <div class="metric-box">
            <div style="font-size:14px; color:#8c786a; font-weight:bold; text-transform:uppercase;">Final Score</div>
            <div style="font-size:48px; color:#4a3b32; font-weight:700; margin-top:5px;">{score:.1f}</div>
            <div style="font-size:14px; color:#8c786a;">out of 100</div>
        </div>
        """, unsafe_allow_html=True)
    with c7:
        st.markdown('<div style="background-color:#ffffff; border:1px solid #e6dfd9; border-radius:8px; padding:20px; box-shadow:0 2px 4px rgba(90,60,40,0.03);">', unsafe_allow_html=True)
        st.markdown("<strong style='font-size:16px; color:#4a3b32;'>Scoring Ledger</strong>", unsafe_allow_html=True)
        st.markdown(f'<div class="deduction-row"><span>Base Score</span><span style="color:#606c38; font-weight:700;">100.0</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="deduction-row"><span>Severity Penalty</span><span style="color:#9c6644; font-weight:600;">-{bk.get("defect_severity_deduction",0):.1f}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="deduction-row"><span>Area Penalty ({union_pct:.1f}%)</span><span style="color:#9c6644; font-weight:600;">-{bk.get("bbox_union_area_penalty",0):.1f}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="deduction-row"><span>Density Penalty</span><span style="color:#9c6644; font-weight:600;">-{bk.get("defect_density_penalty",0):.1f}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="deduction-row" style="border-bottom:none;"><span>Texture Bonus</span><span style="color:#606c38; font-weight:600;">+{bk.get("texture_modifier_points",0):.1f}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c8:
        bg_col = "#606c38" if grade == "A" else "#d4a373" if grade == "B" else "#9c6644" if grade == "C" else "#780000"
        st.markdown(f"""
        <div style="background-color: {bg_col}; border-radius: 12px; padding: 40px 20px; text-align: center; color: white; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <div style="font-size:16px; text-transform:uppercase; font-weight:600;">Visual Grade</div>
            <div style="font-size:64px; font-weight:800; margin-top:5px;">{grade}</div>
        </div>
        """, unsafe_allow_html=True)


    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 4: RECOMMENDATIONS
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header header-mod4"><h3>Module 4 — Furniture Recommendations</h3>
    </div>
    """, unsafe_allow_html=True)

    recs = rec_a.get("recommendations", [])

    st.subheader("Mode A: Top Automatic Suggestions")
    if qa["is_hard_rejected"] or grade == "Reject":
        st.error("**SAFETY ALERT:** This board has critical structural defects and was rejected. It is NOT recommended for furniture manufacturing.")
        st.write(f"**Reasons:** {', '.join(qa.get('hard_rejection_reasons', []))}")
    else:
        if not recs:
            st.warning("No highly suitable applications found due to surface quality.")
        else:
            r_cols = st.columns(3)
            for idx, r in enumerate(recs[:3]):
                bg = "#fefae0" if r["tier"] == "Highly Suitable" else "#faedcd" if r["tier"] == "Suitable" else "#fcece3"
                border = "#606c38" if r["tier"] == "Highly Suitable" else "#d4a373" if r["tier"] == "Suitable" else "#9c6644"
                with r_cols[idx]:
                    st.markdown(f"""
                    <div style="background-color: {bg}; border-left: 4px solid {border}; padding: 15px; border-radius: 6px; border-top: 1px solid #e6dfd9; border-right: 1px solid #e6dfd9; border-bottom: 1px solid #e6dfd9; margin-bottom: 15px;">
                        <h4 style="margin:0; color: #4a3b32; font-size:16px;">{idx+1}. {r['category']}</h4>
                        <p style="margin: 8px 0 0 0; color: #5c4d44; font-size:14px;">Suitability: {r['score']:.1f} / 100</p>
                        <p style="margin: 0; font-size:12px; color:{border}; font-weight:700; text-transform:uppercase;">{r['tier']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    with st.expander("View Reasoning"):
                        if r.get('positive_factors'):
                            for p in r['positive_factors']: st.markdown(f"• Positive: {p}")
                        if r.get('unsuitability_reasons'):
                            for c in r['unsuitability_reasons']: st.markdown(f"• Concern: {c}")
                        if r.get('warnings_advisories'):
                            for w in r['warnings_advisories']: st.markdown(f"• Advisory: {w}")

    st.divider()
    st.subheader("Mode B: Target Evaluator")
    eval_col1, eval_col2 = st.columns([2, 1])
    with eval_col1:
        target = st.selectbox("Select Furniture Type:", FURNITURE_CATEGORIES)
    with eval_col2:
        st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
        run_mode_b = st.button("Evaluate Target")
        
    if run_mode_b:
        rec_b = run_recommend(qa, sp_name, target=target)
        if rec_b:
            ss = rec_b.get("suitability_score", 0)
            st_t = rec_b.get("suitability_tier", "Unsuitable")
            ev = rec_b.get("evaluation", {})
            st.info(f"**Target:** {target} | **Score:** {ss:.1f}/100 | **Tier:** {st_t}")
            if ev.get("summary"): st.write(ev["summary"])
            
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.write("**Positives**")
                for p in ev.get("positive_factors", []): st.write(f"• {p}")
            with ec2:
                st.write("**Advisories**")
                for w in ev.get("warnings_advisories", []): st.write(f"• {w}")
            with ec3:
                st.write("**Concerns**")
                for c in ev.get("unsuitability_reasons", []): st.write(f"• {c}")

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown("""
<p style="font-size: 13px; color: #8c786a; text-align: center; line-height: 1.5;">
<b>Scientific Disclaimer</b> — This system provides visual wood-species classification, surface-defect detection, visual quality assessment, and rule-based furniture recommendations. It is <b>not</b> a certified lumber grading system and does not determine structural strength, mechanical properties, moisture content, or engineering safety.
</p>
""", unsafe_allow_html=True)
