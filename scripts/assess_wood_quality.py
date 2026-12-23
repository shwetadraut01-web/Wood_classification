"""
Module 3: Wood Analysis & Visual Quality Assessment Tool (CLI)
==============================================================
Orchestrates an end-to-end multi-modal visual inspection pipeline:
1. Module 1: Botanical Species Prediction (GLCM + LBP + SVM)
2. Module 1: Surface Texture Feature Diagnostics (GLCM + LBP)
3. Module 2: Localized Defect Detection (YOLOv8n Inference)
4. Module 3: Rule-Based Visual Quality & Grade Assessment Engine

Usage:
    python3 scripts/assess_wood_quality.py <path_to_image> [options]

Examples:
    python3 scripts/assess_wood_quality.py data/wood_defects_yolo/images/test/100000002.jpg
    python3 scripts/assess_wood_quality.py my_plank.jpg --conf 0.25 --device auto
"""

import argparse
import os
import sys
import time
from typing import Dict, Any, Optional

import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import preprocess_image
from src.texture_features import extract_texture_features
from src.quality_assessment import WoodQualityAssessor, DEFECT_SEVERITY_CONFIG
from scripts.predict_wood_defects import predict_wood_defects, DEFAULT_MODEL_PATH as DEFAULT_YOLO_MODEL
from scripts.predict_species import predict_wood_species, DEFAULT_MODEL_PATH as DEFAULT_SPECIES_MODEL

DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "runs", "wood_quality_assessment")


def assess_image_quality(
    image_path: str,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    species_model_path: str = DEFAULT_SPECIES_MODEL,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    device: Optional[str] = "auto",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    save_annotated: bool = True,
) -> Dict[str, Any]:
    """
    Executes the full end-to-end multi-modal quality assessment on a single wood image.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: '{image_path}'")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image file: '{image_path}'")
    orig_h, orig_w = img_bgr.shape[:2]

    # 1. Module 1: Extract Texture Features
    try:
        gray_preprocessed = preprocess_image(image_path, target_size=(512, 512), denoise=True)
        texture_features = extract_texture_features(gray_preprocessed)
    except Exception as e:
        texture_features = None

    # 2. Module 1: Species Prediction
    species_name = "Unknown"
    species_scores = {}
    if os.path.exists(species_model_path):
        try:
            sp_res = predict_wood_species(image_path, model_path=species_model_path)
            species_name = sp_res.get("predicted_species", "Unknown")
            species_scores = sp_res.get("decision_scores", {})
        except Exception:
            species_name = "Unknown"

    # 3. Module 2: YOLOv8 Defect Detection
    yolo_res = predict_wood_defects(
        image_path=image_path,
        model_path=yolo_model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        device=device,
        save_annotated=False,
    )
    detections = yolo_res.get("detections", [])

    # 4. Module 3: Visual Quality Assessment
    assessor = WoodQualityAssessor()
    assessment = assessor.assess_wood_quality(
        detections=detections,
        img_width=orig_w,
        img_height=orig_h,
        texture_features=texture_features,
        species_name=species_name,
    )

    # 5. Render Comprehensive Annotated Visualization
    annotated_output_path = None
    if save_annotated:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_filename = f"{base_name}_quality_assessment.jpg"
        annotated_output_path = os.path.join(output_dir, out_filename)

        annotated_img = img_bgr.copy()

        # Palette for defect classes
        COLOR_PALETTE = [
            (255, 178, 50),   # 0 Quartzity
            (0, 200, 0),      # 1 Live_Knot
            (200, 100, 0),    # 2 Marrow
            (0, 165, 255),    # 3 Resin
            (0, 0, 220),      # 4 Dead_Knot
            (180, 0, 180),    # 5 Knot_with_crack
            (128, 128, 128),  # 6 Knot_missing
            (0, 230, 255),    # 7 Crack
        ]

        # Draw bounding boxes
        for det in detections:
            bbox = det["bbox_pixel"]
            cid = det["class_id"]
            color = COLOR_PALETTE[cid % len(COLOR_PALETTE)]
            x1, y1, x2, y2 = int(bbox["xmin"]), int(bbox["ymin"]), int(bbox["xmax"]), int(bbox["ymax"])
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness=2)

            label = f"{det['class_name']} ({det['confidence_percent']:.0f}%)"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y1 = max(0, y1 - th - 6)
            cv2.rectangle(annotated_img, (x1, label_y1), (x1 + tw + 6, y1), color, cv2.FILLED)
            cv2.putText(
                annotated_img,
                label,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        # Draw Top Assessment Banner
        grade_letter = assessment["visual_grade"]
        score_val = assessment["quality_score"]
        sp_label = species_name.capitalize() if species_name != "Unknown" else "Unspecified"

        banner_bg = (30, 30, 30)
        grade_color = (
            (0, 200, 0)
            if grade_letter == "A"
            else (0, 200, 255)
            if grade_letter == "B"
            else (0, 140, 255)
            if grade_letter == "C"
            else (0, 0, 220)
        )

        banner_h = 50
        banner = np.full((banner_h, orig_w, 3), banner_bg, dtype=np.uint8)
        header_text = f"SPECIES: {sp_label}  |  DEFECTS: {len(detections)}  |  SCORE: {score_val:.1f}/100  |  GRADE: {grade_letter}"
        cv2.putText(banner, header_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(banner, f"[{grade_letter}]", (orig_w - 60, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, grade_color, 2, cv2.LINE_AA)

        combined_view = np.vstack([banner, annotated_img])
        cv2.imwrite(annotated_output_path, combined_view)

    return {
        "image_file": os.path.basename(image_path),
        "image_path": os.path.abspath(image_path),
        "image_dimensions": {"width": orig_w, "height": orig_h},
        "species_classification": {
            "predicted_species": species_name.capitalize() if species_name != "Unknown" else "Not Specified",
            "decision_scores": species_scores,
        },
        "defect_detections": yolo_res,
        "quality_assessment": assessment,
        "annotated_visualization_path": annotated_output_path,
    }


def print_quality_report(res: Dict[str, Any]) -> None:
    """Formats and prints a detailed, user-friendly terminal inspection report."""
    qa = res["quality_assessment"]
    sb = qa["scoring_breakdown"]
    ds = qa["defect_summary"]
    sp = res["species_classification"]
    tx = qa["texture_diagnostics"]
    ctx = qa["species_context"]

    print("\n" + "=" * 78)
    print(" WOOD ANALYSIS & VISUAL QUALITY ASSESSMENT REPORT ")
    print("=" * 78)
    print(f" Image File          : {res['image_file']}")
    print(f" Resolution          : {res['image_dimensions']['width']} x {res['image_dimensions']['height']} px")
    print(f" Botanical Species   : {sp['predicted_species']}")
    print(f" Visual Quality Grade: {qa['visual_grade']}  ({qa['grade_title']})")
    print(f" Composite Score     : {qa['quality_score']:.1f} / 100.0")
    print("-" * 78)

    print(" 1. DEDUCTIVE SCORING BREAKDOWN:")
    print(f"    - Base Starting Score        : {sb['base_score']:6.1f} pts")
    print(f"    - Defect Severity Deduction  : -{sb['defect_severity_deduction']:5.1f} pts  ({ds['total_defects_detected']} defects detected)")
    print(f"    - BBox Union Area Penalty    : -{sb['bbox_union_area_penalty']:5.1f} pts  ({ds['normalized_bbox_union_area_percent']:.2f}% detected bbox area ratio)")
    print(f"    - Defect Density Penalty     : -{sb['defect_density_penalty']:5.1f} pts  (clustering/yield factor)")
    sign = "+" if sb["texture_modifier_points"] >= 0 else ""
    print(f"    - Texture Diagnostic Modifier: {sign}{sb['texture_modifier_points']:5.1f} pts  (surface consistency)")
    print("    -------------------------------------------------------")
    print(f"    = Final Clamped Score        :  {qa['quality_score']:5.1f} / 100.0 pts")

    if qa["is_hard_rejected"]:
        print("\n [!] HARD REJECTION SAFETY GATING TRIGGERED:")
        for r in qa["hard_rejection_reasons"]:
            print(f"     * {r}")

    print("\n 2. DETECTED DEFECTS BREAKDOWN:")
    if ds["total_defects_detected"] == 0:
        print("    [Clear Surface] No localized surface defects detected above confidence threshold.")
    else:
        print("    Idx | Defect Class    | Severity Category   | Conf  | Deduction | Bounding Box [xmin, ymin, xmax, ymax]")
        print("    ---------------------------------------------------------------------------------------------------")
        for i, d in enumerate(ds["itemized_defects"], start=1):
            px = d["bbox_pixel"]
            b_str = f"[{px.get('xmin', 0):5.1f}, {px.get('ymin', 0):5.1f}, {px.get('xmax', 0):5.1f}, {px.get('ymax', 0):5.1f}] px"
            print(f"    #{i:<2} | {d['class_name']:<15} | {d['severity_category']:<19} | {d['confidence']*100:4.1f}% | -{d['deduction_points']:4.1f} pts | {b_str}")

    print("\n 3. SURFACE TEXTURE DIAGNOSTICS:")
    if tx["available"]:
        print(f"    - Grain Contrast Indicator   : {tx['grain_contrast_descriptor']} (GLCM Contrast = {tx['contrast_val']})")
        print(f"    - Surface Uniformity         : {tx['surface_uniformity_descriptor']} (Homogeneity = {tx['homogeneity_val']})")
        print(f"    - Micro-Pattern Regularity   : LBP Uniform Ratio = {tx['lbp_uniform_ratio']*100:.1f}% (Entropy = {tx['entropy_val']})")
    else:
        print("    - Texture extraction was bypassed or unavailable.")

    print("\n 4. WOODWORKING APPLICATION & SUITABILITY:")
    print(f"    - Grade Assessment Summary   : {qa['grade_explanation']}")
    print(f"    - Species Context Notes      : {ctx['species_notes']}")
    print(f"    - Recommended Applications   : {ctx['furniture_suitability']}")

    if res.get("annotated_visualization_path"):
        print("-" * 78)
        print(f" Annotated Assessment Image Saved: {res['annotated_visualization_path']}")

    print("\n [DISCLAIMER]")
    print(f" {qa['disclaimer']}")
    print("=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive Wood Visual Quality & Grade Assessment Tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python3 scripts/assess_wood_quality.py data/wood_defects_yolo/images/test/100000002.jpg
        """,
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to wood plank image file.",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Path to YOLOv8 weights (default: {DEFAULT_YOLO_MODEL})",
    )
    parser.add_argument(
        "--species-model",
        type=str,
        default=DEFAULT_SPECIES_MODEL,
        help=f"Path to Species SVM model (default: {DEFAULT_SPECIES_MODEL})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO detection confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cpu"],
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for annotated assessment images (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving annotated visualization image.",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()

    try:
        result = assess_image_quality(
            image_path=args.image_path,
            yolo_model_path=args.yolo_model,
            species_model_path=args.species_model,
            conf_threshold=args.conf,
            device=args.device,
            output_dir=args.output_dir,
            save_annotated=not args.no_save,
        )
        print_quality_report(result)
    except Exception as err:
        print("\n" + "=" * 78, file=sys.stderr)
        print(" ERROR: Quality Assessment Failed", file=sys.stderr)
        print("=" * 78, file=sys.stderr)
        print(f" {err}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
