# AI-Based Wood Analysis & Furniture Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Detection-YOLOv8n%20(Ultralytics)-00FFFF)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/CV-OpenCV%20%7C%20scikit--image-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Academic%20Prototype-7f4f24)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://woodclassification-ile87dncmgcqhdrramkboc.streamlit.app/)

An integrated, multi-modular computer vision and decision-support framework that automates **botanical wood species identification**, **surface defect detection**, **optical moisture condition screening**, **transparent visual quality grading**, and **explainable furniture suitability recommendation** from standard RGB wood surface images.

> **Live Web App:** Try the deployed dashboard here → **[https://woodclassification-ile87dncmgcqhdrramkboc.streamlit.app/](https://woodclassification-ile87dncmgcqhdrramkboc.streamlit.app/)**

> **Academic Prototype Disclaimer:** This system performs **2D visual surface analysis** using classical computer vision, deep learning object detection, and transparent engineering heuristics. It does **not** replace certified commercial lumber grading standards (e.g., NHLA, EN 1310, ASTM), calibrated physical moisture meters, or structural engineering load calculations.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Motivation & Research Gaps](#motivation--research-gaps)
- [Project Objectives](#project-objectives)
- [System Architecture](#system-architecture)
- [Module Breakdown](#module-breakdown)
- [Supported Classes, Grading & Furniture Matrix](#supported-classes-grading--furniture-matrix)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Installation & Quick Start](#installation--quick-start)
- [CLI Usage & Scripts](#cli-usage--scripts)
- [Running Tests](#running-tests)
- [Model Artifacts & Datasets Note](#model-artifacts--datasets-note)
- [Limitations & Scientific Transparency](#limitations--scientific-transparency)
- [Future Roadmap](#future-roadmap)
- [Project Team](#project-team)

---

## Problem Statement

Timber inspection across sawmills, workshops, and furniture manufacturing units remains heavily dependent on **manual visual grading**. This traditional workflow suffers from four critical limitations:

1. **Subjectivity & Inter-Observer Variability:** Different inspectors frequently assign inconsistent species labels or quality grades to the exact same plank based on personal experience.
2. **Throughput Bottlenecks:** Manual inspection of grain characteristics, cracks, knots, and surface marks is slow and unscalable for high-volume workflows.
3. **Cognitive Fatigue & Missed Defects:** Repetitive visual screening leads to fatigue-induced errors, allowing structural anomalies (such as cracks or missing knots) to pass unnoticed.
4. **Fragmented Decision-Making:** Existing inspection routines treat species identification, defect detection, moisture checks, and end-use allocation as disconnected steps without a unified, reproducible, or digitally traceable standard.

**Proposed Solution:** A unified, cost-effective, software-only pipeline that accepts a single RGB wood photograph, extracts quantitative texture descriptors, localizes surface defects with bounding boxes, computes a mathematically transparent visual quality grade (`A` / `B` / `C` / `Reject`), screens optical moisture cues, and recommends structurally appropriate furniture applications with human-readable explanations.

---

## Motivation & Research Gaps

### Research Gaps Addressed

| Gap in Existing Systems | How This Project Addresses It |
|---|---|
| **Systemic Fragmentation:** Prior studies isolate species classification from defect localization. | Unifies **species classification + defect detection + quality grading + furniture recommendation** in one end-to-end pipeline. |
| **Opaque "Black-Box" Grading:** Many ML graders output a label with no mathematical justification. | Uses an **explicit rule-based scoring engine** with severity deductions and **bounding-box area union** to prevent double-counting overlapping defects. |
| **No Application-Driven Guidance:** Research typically stops at bounding boxes or mAP metrics. | Translates inspection results into **explainable furniture suitability scores** across 8 practical categories with advisories and finishing tips. |
| **Unacknowledged Domain Shift & RGB Limits:** Prototypes often hide dataset bias or claim exact moisture % from RGB pixels. | Implements **temperature-scaled confidence calibration**, **domain-shift warnings**, and honest **experimental visual moisture screening** (no fabricated confidence %). |

### Key Motivations
- **Democratization for SMEs:** Provide a purely software-based diagnostic tool requiring only standard RGB imagery—no expensive hyperspectral or NIR hardware.
- **Structural Safety & Bio-Waste Reduction:** Flag critically defective timber early while redirecting lower-grade planks toward non-load-bearing, aesthetic, or rustic applications.

---

## Project Objectives

1. **Botanical Species Identification (Module 1):** Extract interpretable **24-dimensional GLCM + LBP** texture descriptors and classify 5 commercial wood species using a standardized RBF-kernel SVM (with a transfer-learning pipeline prepared for cross-source generalization).
2. **Automated Defect Detection (Module 2):** Train and evaluate a lightweight **YOLOv8n** object detector to localize and classify 8 wood surface defect types.
3. **Visual Quality Grading (Module 3):** Synthesize defect severity, count, bounding-box union area, and texture metrics into deterministic visual grades (`A`, `B`, `C`, `Reject`).
4. **Explainable Furniture Recommendation (Module 4):** Map species affinity, quality grade, and defect profiles onto 8 furniture categories using both automatic Top-3 ranking (**Mode A**) and targeted category evaluation (**Mode B**).
5. **Interactive Web Application & Moisture Screening (Module 5):** Deliver an accessible **Streamlit** dashboard integrating all modules alongside honest visual surface moisture condition heuristics.

---

## System Architecture

```mermaid
flowchart TD
    A["Input RGB Wood Surface Image"] --> B["Image Preprocessing (OpenCV)"]

    B --> C["Module 1: Texture & Species Engine"]
    C --> C1["GLCM (12-dim -> 8 stats) + LBP (16 stats) = 24-dim Vector"]
    C1 --> C2["StandardScaler + RBF SVM Classifier"]
    C2 --> C3["Calibrated Confidence & Domain-Shift Advisory"]

    B --> D["Module 2: YOLOv8n Defect Detector"]
    D --> D1["8 Defect Classes + Bounding Boxes + Confidence"]

    B --> E["Visual Moisture Heuristic (src/moisture_analyzer.py)"]
    E --> E1["LAB / HSV / Specular Analysis (Apparently Dry / Damp / Stained / Uncertain)"]

    C3 --> F["Module 3: Visual Quality & Grade Engine"]
    C1 --> F
    D1 --> F
    F --> F1["Bounding-Box Union Area + Severity Deductions"]
    F1 --> F2["Visual Grade (A / B / C / Reject) & Score (0-100)"]

    C3 --> G["Module 4: Explainable Furniture Recommender"]
    D1 --> G
    F2 --> G
    G --> G1["Mode A: Automatic Top-3 Recommendations"]
    G --> G2["Mode B: Targeted Furniture Suitability Query"]

    E1 --> H["Module 5: Streamlit Web Dashboard (app.py)"]
    F2 --> H
    G1 --> H
    G2 --> H
    D1 --> H
    C3 --> H
```

---

## Module Breakdown

### Module 1 — Preprocessing, Texture Extraction & Species Classification
- **Files:** `src/preprocessing.py`, `src/glcm_features.py`, `src/lbp_features.py`, `src/texture_features.py`, `src/species_classifier.py`, `scripts/train_species_svm.py`, `scripts/predict_species.py`
- **GLCM Features (8):** Computed at distances `[1, 3, 5]` px and angles `[0°, 45°, 90°, 135°]` with 256 quantization levels across `contrast`, `correlation`, `energy`, and `homogeneity` (mean & std for each).
- **LBP Features (16):** Uniform LBP (`radius=1`, `points=8`, `10` histogram bins) plus 6 statistical moments (`mean`, `std`, `entropy`, `energy`, `uniform_ratio`, `non_uniform_ratio`).
- **Classifier:** `StandardScaler` + `SVC(kernel="rbf", C=100.0, gamma=0.1, class_weight="balanced", random_state=42)`.
- **Calibration & Safeguards:** Temperature-scaled softmax over signed SVM margins (`T = 2.0`), texture diagnostics descriptors, and explicit **domain-shift / ambiguity warnings**.
- **Deep Learning Extension:** Transfer learning script (`scripts/train_species_transfer_learning.py`) and Colab notebook (`notebooks/train_wood_species_transfer_learning.ipynb`) for fine-tuning convolutional backbones (MobileNetV3 / EfficientNet-B0) on multi-scale patches.

### Module 2 — Wood Surface Defect Detection (YOLOv8n)
- **Files:** `scripts/prepare_wood_defect_yolo_dataset.py`, `scripts/check_wood_defect_yolo_dataset.py`, `scripts/check_yolov8_setup.py`, `scripts/train_wood_defect_yolov8.py`, `scripts/evaluate_wood_defect_test.py`, `scripts/predict_wood_defects.py`
- **Architecture:** `yolov8n.pt` (Nano variant, ~3.0M–3.2M parameters) trained for **50 epochs** at **640×640** resolution, batch size **16**, on a **4,000-image** dataset (including a held-out 600-image validation split and 600-image test split).
- **Hardware Support:** Automatic Apple Silicon MPS acceleration with CPU fallback (and CUDA support via PyTorch/Ultralytics).
- **Outputs:** Class IDs, defect names, bounding boxes (pixel & normalized), confidence scores, and annotated overlay images.

### Module 3 — Visual Quality & Grade Assessment Engine
- **Files:** `src/quality_assessment.py`, `scripts/assess_wood_quality.py`
- **Scoring Mechanism:** Starts from `100.0` and applies transparent deductions using:
  - Per-instance **severity hierarchy** (Tier 1 Critical / Tier 2 Moderate / Tier 3 Minor).
  - **2D occupancy-grid bounding-box union area** (`grid_res=1000`) so overlapping boxes are **never double-counted**.
  - Surface texture diagnostics from GLCM and LBP.
  - Hard-rejection safety rules for structurally compromised planks.

### Module 4 — Explainable Furniture Recommendation Engine
- **Files:** `src/furniture_recommendation.py`, `scripts/recommend_furniture.py`, `scripts/integration_test_module4.py`
- **Two Query Modes:**
  - **Mode A (Automatic):** Ranks all 8 furniture categories and returns the **Top-3** most suitable applications with scores, verdicts, reasons, and finishing advisories.
  - **Mode B (Targeted):** Evaluates user-specified furniture (e.g., `"Dining Table"`, `"Executive Desk"`) against the inspected plank.
- **Knowledge Base:** Domain-informed species-to-furniture affinity matrix aligned with standard woodworking references (e.g., USDA Wood Handbook).

### Auxiliary Module — Optical Surface Moisture Screening
- **File:** `src/moisture_analyzer.py`
- **Approach:** Transparent OpenCV heuristic operating in `LAB`, `HSV`, and grayscale color spaces (checking extreme under/overexposure and specular reflection highlights `V > 240 & S < 35`) to flag surfaces as *Apparently Dry*, *Visible Dampness*, *Water Staining*, or *Uncertain*.
- **Scientific Honesty:** Explicitly marked as an *Experimental Computer Vision Heuristic (No AI Model Trained)* with `condition_confidence = None`—never reports fabricated moisture percentages or fake confidence scores.

### Module 5 — Streamlit Interactive Web Dashboard
- **Files:** `app.py`, `.streamlit/config.toml`, `run.bat`
- Provides a browser-based UI unifying image upload, species identification & diagnostics, YOLOv8 defect visualization, visual moisture screening, quality grading breakdown, and interactive furniture recommendations.

---

## Supported Classes, Grading & Furniture Matrix

### 1. Botanical Wood Species (5)
`Oak` · `Pine` · `Walnut` · `Sheesham` · `Mahogany`

### 2. Surface Defect Classes & Severity Tiers (8)

| Class ID | Defect Class | Severity Tier | Category | Base Deduction |
|:---:|---|:---:|---|:---:|
| 7 | `Crack` | Tier 1 | Critical Structural | −25.0 pts |
| 5 | `Knot_with_crack` | Tier 1 | Critical Structural | −25.0 pts |
| 6 | `Knot_missing` | Tier 1 | Critical Structural | −22.0 pts |
| 4 | `Dead_Knot` | Tier 1 | Critical Structural | −20.0 pts |
| 1 | `Live_Knot` | Tier 2 | Moderate Aesthetic | −10.0 pts |
| 3 | `Resin` | Tier 2 | Moderate Aesthetic | −8.0 pts |
| 2 | `Marrow` | Tier 3 | Minor Superficial | −4.0 pts |
| 0 | `Quartzity` | Tier 3 | Minor Superficial | −3.0 pts |

### 3. Visual Quality Grades

| Grade | Label | Criteria |
|---|---|---|
| **Grade A** | Select / Clear | Score ≥ `85.0`, ≤ 1 minor defect, 0 critical defects, union area < `1%` |
| **Grade B** | Commercial / Standard | Score `65.0 – 84.9`, sound defects allowed, union area < `4%` |
| **Grade C** | Utility / Rustic | Score `40.0 – 64.9`, multiple defects/cracks, union area `4% – 10%` |
| **Reject** | Unusable | Score < `40.0` or triggered hard rejection safety check |

### 4. Furniture Categories (8) & Suitability Tiers
- **Categories:** `Dining Table`, `Coffee Table`, `Chair / Seating`, `Bed Frame`, `Cabinet / Wardrobe`, `Bookshelf / Shelving`, `Executive Desk`, `Decorative / Accent`
- **Suitability Tiers:**
  - **Highly Suitable:** Score ≥ `80.0`
  - **Suitable:** Score `65.0 – 79.9`
  - **Conditionally Suitable:** Score `45.0 – 64.9`
  - **Unsuitable:** Score < `45.0` (or Grade `Reject` / hard rejection)

---

## Experimental Results

### Module 1 — Classical SVM Species Classifier (24-dim GLCM + LBP)
Trained/evaluated on **1,648 images** (`1,153` train / `247` validation / `248` test; image-level split):

| Metric | Validation (247 img) | Held-Out Test (248 img) |
|---|:---:|:---:|
| **Accuracy** | `98.38%` | `95.97%` |
| **Macro Precision** | `98.67%` | `96.58%` |
| **Macro Recall** | `98.52%` | `96.71%` |
| **Macro F1** | `98.59%` | `96.64%` |
| **Weighted F1** | `98.38%` | `95.96%` |

> **Important External Validation Finding:** When tested on 4 out-of-distribution macroscopic web photographs (`walnut`, `sheesham`, `oak`, `pine`), raw accuracy dropped to **25.00% (1/4)** because of **WOOD-AUTH vs. GOIMAI dataset confounding** (see [Limitations](#limitations--scientific-transparency)). However, the calibration/uncertainty engine successfully flagged **100% (4/4)** of those out-of-domain predictions with domain-shift advisories instead of outputting overconfident wrong answers.

---

### Module 2 — Baseline YOLOv8n Defect Detection (`exp1_yolov8n`)
Trained for **50 epochs** (best mAP@50 at epoch 43: `68.41%`; best mAP@50–95 at epoch 47: `38.78%`; checkpoint size: `5.93 MB`).

#### Overall Validation vs. Held-Out Test Performance

| Metric | Validation (600 img) | Test (600 img) | Delta (Test − Val) |
|---|:---:|:---:|:---:|
| **Precision** | `72.99%` | `62.68%` | −10.31% |
| **Recall** | `63.00%` | `60.37%` | −2.63% |
| **mAP@50** | `67.12%` | `62.46%` | −4.66% |
| **mAP@50–95** | `38.78%` | `34.22%` | −4.56% |

#### Per-Class Test Set Breakdown

| Class ID | Defect Class | Precision | Recall | Test mAP@50 | Test mAP@50–95 | Val mAP@50 |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 4 | `Dead_Knot` | `75.51%` | `77.62%` | **`83.58%`** | `45.00%` | `87.18%` |
| 2 | `Marrow` | `68.91%` | `84.09%` | **`82.94%`** | `54.62%` | `84.24%` |
| 3 | `Resin` | `73.55%` | `77.78%` | **`81.24%`** | `41.63%` | `75.10%` |
| 1 | `Live_Knot` | `82.20%` | `71.78%` | **`79.74%`** | `37.13%` | `79.48%` |
| 7 | `Crack` | `65.17%` | `64.00%` | `62.83%` | `35.54%` | `76.30%` |
| 5 | `Knot_with_crack` | `53.84%` | `57.65%` | `52.14%` | `30.83%` | `51.58%` |
| 6 | `Knot_missing` | `53.36%` | `40.00%` | `45.40%` | `21.39%` | `57.35%` |
| 0 | `Quartzity` | `28.89%` | `10.00%` | `11.81%` | `7.64%` | `25.71%` |

---

### End-to-End Integration Test Samples (Modules 1–4)
Representative results across 7 held-out test images:

| Test Image | Condition | Observed Grade | Quality Score |
|---|---|:---:|:---:|
| `100500012.jpg` | Flawless clear plank (0 defects) | **Grade A** | `100.0 / 100` |
| `100700071.jpg` | Select plank with 1 minor superficial mark | **Grade A** | `94.5 / 100` |
| `100000033.jpg` | Sound live knots | **Grade B** | `75.0 / 100` |
| `100000002.jpg` | Minor knots & mineral streaks | **Grade B** | `69.3 / 100` |
| `100100045.jpg` | Moderate knot-clustered rustic surface | **Grade C** | `62.7 / 100` |
| `100000046.jpg` | Resin pocket & dead knot | **Grade C** | `50.4 / 100` |
| `100000074.jpg` | Severe structurally compromised crack | **Reject** | `19.8 / 100` |

---

## Repository Structure

```text
Wood_classification/
├── app.py                                      # Module 5: Streamlit web dashboard
├── main.py                                     # Initial Module 1 scaffold entry point
├── run.bat                                     # Windows launcher for virtual env + Streamlit app
├── requirements.txt                            # Python dependencies
├── create_doc.py                               # Helper script to generate project review DOCX slides
├── .streamlit/
│   └── config.toml                             # Streamlit theme and browser configuration
├── notebooks/
│   └── train_wood_species_transfer_learning.ipynb  # Colab/GPU transfer learning notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                        # Image loading, resizing & normalization
│   ├── glcm_features.py                        # GLCM spatial texture descriptors
│   ├── lbp_features.py                         # Uniform LBP histogram & statistical moments
│   ├── texture_features.py                     # Unified 24-dim GLCM + LBP extractor
│   ├── species_classifier.py                   # Calibrated SVM wrapper & domain-shift diagnostics
│   ├── moisture_analyzer.py                    # Visual surface moisture condition heuristic
│   ├── quality_assessment.py                   # Module 3: BBox union & A/B/C/Reject grader
│   └── furniture_recommendation.py             # Module 4: Explainable Mode A/B recommender
├── scripts/
│   ├── inspect_wood_dataset.py                 # Raw species dataset audit
│   ├── prepare_species_dataset.py              # Species dataset formatting & manifest builder
│   ├── split_species_dataset.py                # Train/val/test splitter
│   ├── check_species_dataset.py                # Dataset integrity checker
│   ├── check_species_split.py                  # Split verification & leakage check
│   ├── verify_species_training_readiness.py    # Gate checking verified species labels
│   ├── train_species_svm.py                    # Train & evaluate GLCM+LBP SVM baseline
│   ├── train_provisional_surface_svm.py        # Isolated provisional surface-image SVM experiment
│   ├── train_species_transfer_learning.py      # Deep transfer learning training script
│   ├── predict_species.py                      # Single-image species inference CLI
│   ├── evaluate_external_species.py            # Out-of-domain external validation evaluator
│   ├── collect_wood_images.py                  # Wood image collection helper
│   ├── collect_moisture_images.py              # Moisture image collection helper (uses PEXELS_API_KEY env var)
│   ├── inspect_wood_defect_dataset.py          # Defect dataset inspection
│   ├── prepare_wood_defect_yolo_dataset.py     # Convert defect dataset to YOLO format
│   ├── check_wood_defect_yolo_dataset.py       # Validate YOLO labels & bounding boxes
│   ├── check_yolov8_setup.py                   # Verify Ultralytics & hardware setup
│   ├── train_wood_defect_yolov8.py             # Train baseline YOLOv8n defect detector
│   ├── evaluate_wood_defect_test.py            # Held-out test evaluation & metrics
│   ├── predict_wood_defects.py                 # Single-image defect detection CLI
│   ├── assess_wood_quality.py                  # End-to-end Modules 1–3 grading CLI
│   ├── recommend_furniture.py                  # End-to-end Modules 1–4 recommendation CLI
│   └── integration_test_module4.py             # Multi-specimen integration test runner
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_glcm_features.py
│   ├── test_lbp_features.py
│   ├── test_texture_features.py
│   ├── test_species_svm.py
│   ├── test_predict_wood_defects.py
│   ├── test_quality_assessment.py
│   ├── test_furniture_recommendation.py
│   └── test_app_helpers.py
├── models/
│   └── species_svm_metadata.json               # Saved SVM configuration & benchmark metrics
└── data/
    ├── sample_images/                          # Sample images for quick local testing
    └── wood_species/metadata/                  # CSV dataset & split manifests
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Computer Vision & Image Processing:** `opencv-python`, `scikit-image`, `Pillow`
- **Deep Learning & Object Detection:** `ultralytics` (YOLOv8), PyTorch (`torch`, `torchvision` for transfer learning & MPS/CUDA inference)
- **Classical ML & Feature Pipelines:** `scikit-learn`, `numpy`, `joblib`
- **Data, Visualization & Config:** `pandas`, `matplotlib`, `pyyaml`
- **Web Interface:** `streamlit`
- **Testing:** `pytest`

---

## Installation & Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/shwetadraut01-web/Wood_classification.git
cd Wood_classification
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Web App
```bash
streamlit run app.py
```
On Windows, once `venv` is created, you can also double-click or run:
```powershell
.\run.bat
```

---

## CLI Usage & Scripts

### Species Classification (Module 1)
```bash
# Train & evaluate baseline SVM (requires verified species dataset splits)
python scripts/train_species_svm.py

# Run external validation / domain-shift evaluation
python scripts/evaluate_external_species.py

# Fine-tune transfer learning model (recommended on GPU / Google Colab)
python scripts/train_species_transfer_learning.py --epochs 15 --batch-size 32
```

### Defect Detection (Module 2)
```bash
# Verify YOLOv8 / hardware setup
python scripts/check_yolov8_setup.py

# Validate YOLO dataset structure and labels
python scripts/check_wood_defect_yolo_dataset.py

# Train baseline YOLOv8n detector (50 epochs, 640x640)
python scripts/train_wood_defect_yolov8.py

# Single-image defect detection
python scripts/predict_wood_defects.py path/to/wood_image.jpg --conf 0.25 --device cpu
```

### Quality Grading (Module 3)
```bash
python scripts/assess_wood_quality.py path/to/wood_image.jpg --conf 0.25
```

### Furniture Recommendation (Module 4)
```bash
# Mode A: Automatic Top-3 recommendations
python scripts/recommend_furniture.py path/to/wood_image.jpg

# Mode B: Evaluate a specific furniture category
python scripts/recommend_furniture.py path/to/wood_image.jpg --target-furniture "Dining Table" --conf 0.30
```

> **Note:** To collect moisture reference images with `scripts/collect_moisture_images.py`, export your own Pexels API key in the environment variable `PEXELS_API_KEY`. No API keys are stored in this repository.

---

## Running Tests

Run the full unit test suite with `pytest`:
```bash
pytest -v
```

Or run individual test modules, e.g.:
```bash
pytest tests/test_quality_assessment.py tests/test_furniture_recommendation.py tests/test_species_svm.py
```

---

## Model Artifacts & Datasets Note

To keep the repository lightweight and clean, large datasets and trained binary weights are **not tracked in Git**:
- `models/species_svm_pipeline.joblib` (generated by `scripts/train_species_svm.py`)
- `models/provisional_surface_svm.joblib` (generated by `scripts/train_provisional_surface_svm.py`)
- `runs/wood_defect_yolov8/exp1_yolov8n/weights/best.pt` (generated by `scripts/train_wood_defect_yolov8.py`)
- Raw/processed image datasets under `data/` and experiment outputs under `runs/`

Place your trained `.joblib` and `best.pt` artifacts in the default paths shown above (also referenced in `app.py`) to enable full live inference in the web dashboard and CLI tools.

---

## Limitations & Scientific Transparency

1. **Dataset Source Confounding (Module 1):** In the baseline SVM dataset, `Oak`, `Pine`, and `Walnut` originate from `WOOD-AUTH` (200×200 px microscopic scans), whereas `Sheesham` and `Mahogany` originate from `GOIMAI` (macroscopic smartphone photos). As a result, high internal test accuracy (`95.97%`) partly reflects capture-domain differences. Specimen-level leakage cannot be ruled out from available metadata.
2. **Class Imbalance & Hard Defects (Module 2):** `Live_Knot` and `Dead_Knot` account for over 75% of defect instances. Low-contrast defects (`Quartzity`, mAP@50 = `11.81%`) and compound defects (`Knot_with_crack`, mAP@50 = `52.14%`) remain challenging for the 3M-parameter YOLOv8n baseline.
3. **RGB Moisture Limitation:** Standard RGB photographs cannot reliably measure exact wood moisture content (%) due to lighting, finish, and natural species color variations. `src/moisture_analyzer.py` is strictly an experimental visual cue screener, not a moisture meter replacement.
4. **Heuristic Grading & Recommendations:** Quality grades (`A`/`B`/`C`/`Reject`) and furniture suitability scores are transparent academic heuristics, not certified structural engineering or commercial lumber grading stamps.

---

## Future Roadmap

- [ ] **Experiment 2 — Higher-Capacity Defect Detector:** Benchmark **YOLOv8s** (~11.2M params) on identical splits to improve recall on `Quartzity`, `Crack`, and `Knot_with_crack`, plus targeted augmentation for rare classes.
- [ ] **Cross-Source Species Dataset & Transfer Learning:** Collect unified multi-source macroscopic imagery across all 5 species and deploy fine-tuned **MobileNetV3 / EfficientNet-B0** weights (`models/species_transfer_model.pt`).
- [ ] **Sensor-Calibrated Moisture Regression:** Pair RGB/HSV + texture features with handheld pin/pinless moisture meter ground-truth readings to train a Random Forest / SVR regressor evaluated via MAE, RMSE, and R².
- [ ] **Exportable PDF Inspection Reports:** Generate downloadable PDF summaries containing annotated imagery, grading breakdowns, and recommendations directly from the Streamlit dashboard.
- [ ] **Edge & Real-Time Deployment:** Explore ONNX/TensorRT quantization for faster inference on modest hardware.

---

## Project Team

| Member | Primary Module / Contribution |
|---|---|
| **Mrunali** | Module 1 — Feature Engineering (GLCM & LBP) & Species Classification (SVM) |
| **Shweta** | Module 2 — YOLOv8n Surface Defect Detection & Dataset Engineering |
| **Shreya** | Module 3 — Algorithmic Visual Quality Grading & Area-Union Engine |
| **Atharva** | Module 4 & 5 — Explainable Furniture Recommendation Engine & Streamlit Web Dashboard |

---

*Built as an academic computer vision and applied machine learning project. All evaluations, metrics, and limitations are reported transparently from repository experiment artifacts.*
