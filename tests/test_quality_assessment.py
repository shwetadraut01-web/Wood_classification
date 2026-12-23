"""
Unit & Integration Test Suite for Module 3 Visual Quality Assessment Engine
===========================================================================
Tests functionality, mathematical integrity, edge cases, and safety gating:
1. Zero defects yields Grade A with ~100.0 points.
2. Bounding-box union area prevents double-counting on overlapping detections.
3. Area penalty correctly scales from 0.0 to 40.0 (at 10% area).
4. Defect severity deductions match configured tier values.
5. Defect density penalties trigger correctly across count thresholds.
6. Hard rejection triggers for excessive area (>10%), massive cracks, and large voids.
7. Score clamping guarantees [0.0, 100.0] interval.
8. Grade assignment logic accurately sorts into Grades A, B, C, and Reject.
9. Species context provides woodworking application notes without modifying defect scores.
"""

import os
import sys
import pytest
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.quality_assessment import (
    WoodQualityAssessor,
    compute_bounding_box_union_area,
    DEFECT_SEVERITY_CONFIG,
)


@pytest.fixture
def assessor():
    return WoodQualityAssessor()


def test_zero_defects_yields_grade_a(assessor):
    """Verifies that a clear defect-free plank achieves Grade A with a top score."""
    res = assessor.assess_wood_quality(
        detections=[],
        img_width=1000,
        img_height=500,
        texture_features={"glcm_homogeneity_mean": 0.35, "glcm_contrast_mean": 40.0, "lbp_histogram_entropy": 2.2},
        species_name="Oak",
    )

    assert res["quality_score"] >= 95.0
    assert res["visual_grade"] == "A"
    assert res["is_hard_rejected"] is False
    assert res["defect_summary"]["total_defects_detected"] == 0
    assert res["defect_summary"]["normalized_bbox_union_area_ratio"] == 0.0


def test_bounding_box_union_overlapping_boxes():
    """Verifies that overlapping bounding boxes are merged without double-counting."""
    # Two identical boxes covering the exact same 10% region: [0.1, 0.1, 0.3, 0.3] -> 0.2 x 0.2 = 0.04 (4%)
    box1 = {"bbox_normalized": {"x_center": 0.2, "y_center": 0.2, "width": 0.2, "height": 0.2}}
    box2 = {"bbox_normalized": {"x_center": 0.2, "y_center": 0.2, "width": 0.2, "height": 0.2}}

    union_area = compute_bounding_box_union_area([box1, box2], img_width=1000, img_height=1000)
    # Expected area is ~0.04 (4%), NOT 0.08 (double counted)
    assert 0.038 <= union_area <= 0.042

    # Two disjoint boxes of 4% each -> union should be ~0.08
    box3 = {"bbox_normalized": {"x_center": 0.7, "y_center": 0.7, "width": 0.2, "height": 0.2}}
    union_disjoint = compute_bounding_box_union_area([box1, box3], img_width=1000, img_height=1000)
    assert 0.078 <= union_disjoint <= 0.082


def test_area_penalty_scaling(assessor):
    """Verifies area penalty: 0% -> 0 pts, 5% -> 20 pts, 10% -> 40 pts (max cap)."""
    assert assessor.calculate_area_penalty(0.0) == 0.0
    assert pytest.approx(assessor.calculate_area_penalty(0.05), 0.01) == 20.0
    assert pytest.approx(assessor.calculate_area_penalty(0.10), 0.01) == 40.0
    # Over 10% remains capped at 40.0
    assert assessor.calculate_area_penalty(0.25) == 40.0


def test_defect_severity_deductions(assessor):
    """Verifies that individual defect severity deductions match config values."""
    detections = [
        {"class_name": "Crack", "class_id": 7, "confidence": 0.85},
        {"class_name": "Live_Knot", "class_id": 1, "confidence": 0.90},
        {"class_name": "Quartzity", "class_id": 0, "confidence": 0.45},
    ]
    total_ded, itemized = assessor.calculate_defect_penalties(detections)

    # Crack (25) + Live_Knot (10) + Quartzity (3) = 38.0
    assert total_ded == 38.0
    assert len(itemized) == 3
    assert itemized[0]["severity_tier"] == 1
    assert itemized[1]["severity_tier"] == 2
    assert itemized[2]["severity_tier"] == 3


def test_defect_density_penalty(assessor):
    """Verifies count-based clustering penalties."""
    assert assessor.calculate_density_penalty(0) == 0.0
    assert assessor.calculate_density_penalty(2) == 0.0
    assert assessor.calculate_density_penalty(3) == 5.0
    assert assessor.calculate_density_penalty(4) == 5.0
    assert assessor.calculate_density_penalty(5) == 15.0
    assert assessor.calculate_density_penalty(10) == 15.0


def test_hard_rejection_triggers(assessor):
    """Verifies safety gating triggers that automatically produce Grade Reject."""
    # 1. Excessive area coverage (>= 10%)
    is_rej, reasons = assessor.check_hard_rejection_triggers(
        union_area_ratio=0.12, itemized_defects=[], img_width=1000, img_height=1000
    )
    assert is_rej is True
    assert any("Defect coverage excessive" in r for r in reasons)

    # 2. Catastrophic crack spanning >= 40% of plank length
    crack_defect = [{
        "class_name": "Crack",
        "bbox_pixel": {"xmin": 100, "ymin": 200, "xmax": 600, "ymax": 250}, # 500px span / 1000px = 50%
        "bbox_normalized": {"x_center": 0.35, "y_center": 0.22, "width": 0.50, "height": 0.05},
        "severity_tier": 1,
    }]
    is_rej, reasons = assessor.check_hard_rejection_triggers(
        union_area_ratio=0.02, itemized_defects=crack_defect, img_width=1000, img_height=1000
    )
    assert is_rej is True
    assert any("Catastrophic continuous crack" in r for r in reasons)

    # 3. Missing knot void >= 4% of total area
    void_defect = [{
        "class_name": "Knot_missing",
        "bbox_pixel": {"xmin": 100, "ymin": 100, "xmax": 350, "ymax": 300},
        "bbox_normalized": {"x_center": 0.22, "y_center": 0.20, "width": 0.25, "height": 0.20}, # 0.25 x 0.20 = 0.05 (5%)
        "severity_tier": 1,
    }]
    is_rej, reasons = assessor.check_hard_rejection_triggers(
        union_area_ratio=0.05, itemized_defects=void_defect, img_width=1000, img_height=1000
    )
    assert is_rej is True
    assert any("Severe missing knot void" in r for r in reasons)


def test_score_clamping(assessor):
    """Verifies that severe penalty accumulation clamps neatly to 0.0."""
    severe_detections = [
        {"class_name": "Crack", "class_id": 7, "bbox_normalized": {"x_center": 0.5, "y_center": 0.5, "width": 0.3, "height": 0.3}},
        {"class_name": "Knot_with_crack", "class_id": 5, "bbox_normalized": {"x_center": 0.2, "y_center": 0.2, "width": 0.2, "height": 0.2}},
        {"class_name": "Dead_Knot", "class_id": 4, "bbox_normalized": {"x_center": 0.8, "y_center": 0.8, "width": 0.2, "height": 0.2}},
        {"class_name": "Crack", "class_id": 7, "bbox_normalized": {"x_center": 0.1, "y_center": 0.9, "width": 0.2, "height": 0.2}},
        {"class_name": "Knot_missing", "class_id": 6, "bbox_normalized": {"x_center": 0.9, "y_center": 0.1, "width": 0.2, "height": 0.2}},
    ]
    res = assessor.assess_wood_quality(severe_detections, img_width=1000, img_height=1000)
    assert res["quality_score"] == 0.0
    assert res["visual_grade"] == "Reject"


def test_grade_boundaries(assessor):
    """Verifies proper categorization into Grade A, Grade B, Grade C, and Grade Reject."""
    # Grade B scenario: single Live_Knot (10 pt deduction + 4 pt area penalty -> 86.0 pts, Grade B due to moderate defect)
    b_det = [{"class_name": "Live_Knot", "class_id": 1, "bbox_normalized": {"x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}}]
    res_b = assessor.assess_wood_quality(b_det, img_width=1000, img_height=1000)
    assert res_b["visual_grade"] == "B"
    assert res_b["quality_score"] == 86.0

    # Grade C scenario: two Dead_Knots (40 pt deduction) + 3% area
    c_det = [
        {"class_name": "Dead_Knot", "class_id": 4, "bbox_normalized": {"x_center": 0.3, "y_center": 0.3, "width": 0.15, "height": 0.15}},
        {"class_name": "Dead_Knot", "class_id": 4, "bbox_normalized": {"x_center": 0.7, "y_center": 0.7, "width": 0.15, "height": 0.15}},
    ]
    res_c = assessor.assess_wood_quality(c_det, img_width=1000, img_height=1000)
    assert res_c["visual_grade"] == "C"
    assert 40.0 <= res_c["quality_score"] < 65.0


def test_species_context_generation(assessor):
    """Verifies that species context is descriptive and does not alter defect scoring."""
    det = [{"class_name": "Live_Knot", "class_id": 1, "bbox_normalized": {"x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}}]

    res_pine = assessor.assess_wood_quality(det, img_width=1000, img_height=1000, species_name="Pine")
    res_walnut = assessor.assess_wood_quality(det, img_width=1000, img_height=1000, species_name="Walnut")

    # Score must be identical regardless of species
    assert res_pine["quality_score"] == res_walnut["quality_score"]

    # Contextual notes must differ appropriately
    assert "Pine" in res_pine["species_context"]["species_notes"]
    assert "Walnut" in res_walnut["species_context"]["species_notes"]


if __name__ == "__main__":
    pytest.main(["-v", __file__])
