"""
Module 4: Wood Analysis & Furniture Recommendation Tool (CLI)
=============================================================
Executes the full end-to-end multi-modal timber intelligence pipeline:
1. Module 1: Botanical Wood Species Classification (GLCM + LBP + SVM)
2. Module 1: Surface Texture Feature Diagnostics (GLCM + LBP)
3. Module 2: Localized Defect Detection (YOLOv8n Inference)
4. Module 3: Rule-Based Visual Quality & Grade Assessment Engine
5. Module 4: Explainable Furniture Recommendation Engine (Mode A & Mode B)

Usage:
    # Mode A: Automatic Top-3 Furniture Recommendations
    python3 scripts/recommend_furniture.py <path_to_image>

    # Mode B: User-Targeted Furniture Evaluation
    python3 scripts/recommend_furniture.py <path_to_image> --target-furniture "Dining Table"

Examples:
    python3 scripts/recommend_furniture.py data/wood_defects_yolo/images/test/100000002.jpg
    python3 scripts/recommend_furniture.py my_wood.jpg --target-furniture "Executive Desk" --conf 0.30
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
from src.quality_assessment import WoodQualityAssessor
from src.furniture_recommendation import FurnitureRecommender, FURNITURE_CATEGORIES
from scripts.predict_wood_defects import predict_wood_defects, DEFAULT_MODEL_PATH as DEFAULT_YOLO_MODEL
from scripts.predict_species import predict_wood_species, DEFAULT_MODEL_PATH as DEFAULT_SPECIES_MODEL

DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "runs", "furniture_recommendations")


def run_full_recommendation_pipeline(
    image_path: str,
    target_furniture: Optional[str] = None,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    species_model_path: str = DEFAULT_SPECIES_MODEL,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    device: Optional[str] = "auto",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    save_annotated: bool = True,
) -> Dict[str, Any]:
    """
    Runs the complete 4-module timber intelligence and furniture recommendation pipeline.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: '{image_path}'")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image file: '{image_path}'")
    orig_h, orig_w = img_bgr.shape[:2]

    # 1. Module 1: Texture Feature Extraction
    try:
        gray_preprocessed = preprocess_image(image_path, target_size=(512, 512), denoise=True)
        texture_features = extract_texture_features(gray_preprocessed)
    except Exception:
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
    quality_result = assessor.assess_wood_quality(
        detections=detections,
        img_width=orig_w,
        img_height=orig_h,
        texture_features=texture_features,
        species_name=species_name,
    )

    # 5. Module 4: Furniture Recommendations
    recommender = FurnitureRecommender()
    if target_furniture:
        recommendation_result = recommender.evaluate_target(
            category_name=target_furniture,
            quality_assessment_result=quality_result,
            species_name=species_name,
        )
    else:
        recommendation_result = recommender.recommend_top3(
            quality_assessment_result=quality_result,
            species_name=species_name,
        )

    # 6. Render Annotated Visualization
    annotated_output_path = None
    if save_annotated:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_filename = f"{base_name}_furniture_recommendation.jpg"
        annotated_output_path = os.path.join(output_dir, out_filename)

        annotated_img = img_bgr.copy()

        # Defect color palette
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

        # Draw detected bounding boxes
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

        # Draw Top Assessment & Recommendation Banner
        sp_label = species_name.capitalize() if species_name != "Unknown" else "Unspecified"
        grade_letter = quality_result["visual_grade"]
        score_val = quality_result["quality_score"]

        if target_furniture:
            top_rec_text = f"TARGET: {recommendation_result['target_category']} ({recommendation_result['suitability_score']:.0f}/100 - {recommendation_result['suitability_tier']})"
        else:
            recs = recommendation_result.get("recommendations", [])
            if recs:
                top_rec_text = f"TOP REC: {recs[0]['category']} ({recs[0]['score']:.0f}/100)"
            else:
                top_rec_text = "NO RECOMMENDED FURNITURE (REJECT)"

        banner_h = 60
        banner = np.full((banner_h, orig_w, 3), (25, 25, 25), dtype=np.uint8)
        line1 = f"SPECIES: {sp_label}  |  GRADE: {grade_letter} ({score_val:.1f}/100)  |  DEFECTS: {len(detections)}"
        cv2.putText(banner, line1, (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(banner, top_rec_text, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)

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
        "quality_assessment": quality_result,
        "furniture_recommendations": recommendation_result,
        "annotated_visualization_path": annotated_output_path,
    }


def print_recommendation_report(res: Dict[str, Any]) -> None:
    """Prints a clean, formatted terminal recommendation report."""
    qa = res["quality_assessment"]
    sp = res["species_classification"]
    ds = qa["defect_summary"]
    rec = res["furniture_recommendations"]

    print("\n" + "=" * 80)
    print(" WOOD ANALYSIS & FURNITURE RECOMMENDATION REPORT ")
    print("=" * 80)
    print(f" Image File          : {res['image_file']}")
    print(f" Resolution          : {res['image_dimensions']['width']} x {res['image_dimensions']['height']} px")
    print(f" Botanical Species   : {sp['predicted_species']}")
    print(f" Visual Quality Grade: {qa['visual_grade']}  ({qa['grade_title']})")
    print(f" Quality Score       : {qa['quality_score']:.1f} / 100.0 pts")
    print(f" Defects Detected    : {ds['total_defects_detected']} (Normalized BBox Area: {ds['normalized_bbox_union_area_percent']:.2f}%)")
    print("-" * 80)

    mode = rec.get("mode", "")
    print(f" MODE: {mode}\n")

    if "target_category" in rec:
        # MODE B: Targeted Selection
        ev = rec["evaluation"]
        print(f" TARGET FURNITURE CATEGORY: {rec['target_category']}")
        print(f" Suitability Score        : {rec['suitability_score']:.1f} / 100.0 pts")
        print(f" Suitability Tier         : {rec['suitability_tier']}")
        print(f" Summary Verdict          : {ev['summary']}")
        print("-" * 80)

        if ev["positive_factors"]:
            print(" POSITIVE FACTORS (✓):")
            for pf in ev["positive_factors"]:
                print(f"   ✓ {pf}")

        if ev["warnings_advisories"]:
            print("\n ADVISORIES & CRAFTSMANSHIP WARNINGS (⚠):")
            for w in ev["warnings_advisories"]:
                print(f"   ⚠ {w}")

        if ev["unsuitability_reasons"]:
            print("\n DISQUALIFICATION / RISK FACTORS (✗):")
            for ur in ev["unsuitability_reasons"]:
                print(f"   ✗ {ur}")

    else:
        # MODE A: Top 3 Recommendations
        recs = rec.get("recommendations", [])
        if not recs:
            print(" [!] NO SUITABLE FURNITURE APPLICATIONS FOUND")
            print(f"     Reason: {rec.get('safety_advisory', 'Visual Grade Reject triggered.')}")
        else:
            print(" TOP RECOMMENDED FURNITURE APPLICATIONS:")
            for idx, r in enumerate(recs, start=1):
                print(f"\n #{idx}. {r['category'].upper()} — Suitability Score: {r['score']:.1f}/100.0 ({r['tier']})")
                print(f"     Verdict : {r['summary']}")
                if r["positive_factors"]:
                    print("     Reasons :")
                    for pf in r["positive_factors"]:
                        print(f"       ✓ {pf}")
                if r["warnings_advisories"]:
                    print("     Advisories:")
                    for w in r["warnings_advisories"]:
                        print(f"       ⚠ {w}")

    if res.get("annotated_visualization_path"):
        print("\n" + "-" * 80)
        print(f" Annotated Recommendation Image Saved: {res['annotated_visualization_path']}")

    print("\n [DISCLAIMER]")
    print(" Image-based visual and woodworking application guidance only.")
    print(" Does not certify structural load capacity or official lumber grading.")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Explainable Wood Analysis and Furniture Recommendation System.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mode A: Automatic Top-3 Recommendations
  python3 scripts/recommend_furniture.py data/wood_defects_yolo/images/test/100000002.jpg

  # Mode B: Evaluate Target Application
  python3 scripts/recommend_furniture.py data/wood_defects_yolo/images/test/100000002.jpg --target-furniture "Dining Table"
        """,
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to wood plank surface image.",
    )
    parser.add_argument(
        "--target-furniture",
        type=str,
        default=None,
        help=f"Target furniture application to evaluate (Options: {', '.join(FURNITURE_CATEGORIES)})",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Path to trained YOLOv8 defect detector weights (default: {DEFAULT_YOLO_MODEL})",
    )
    parser.add_argument(
        "--species-model",
        type=str,
        default=DEFAULT_SPECIES_MODEL,
        help=f"Path to trained species SVM pipeline (default: {DEFAULT_SPECIES_MODEL})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25)",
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
        help=f"Output directory for annotated recommendation visualization (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated visualization to disk.",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()

    try:
        result = run_full_recommendation_pipeline(
            image_path=args.image_path,
            target_furniture=args.target_furniture,
            yolo_model_path=args.yolo_model,
            species_model_path=args.species_model,
            conf_threshold=args.conf,
            device=args.device,
            output_dir=args.output_dir,
            save_annotated=not args.no_save,
        )
        print_recommendation_report(result)
    except Exception as err:
        print("\n" + "=" * 80, file=sys.stderr)
        print(" ERROR: Recommendation Pipeline Failed", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        print(f" {err}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
