"""
Module 3: Wood Visual Quality & Grade Assessment Engine
========================================================
Implements a multi-factor, rule-based engineering heuristic for evaluating
wood plank visual surface quality and assigning standardized visual grades.

Synthesizes:
1. Localized YOLOv8 defect detections (class, severity, count, bounding-box union area)
2. GLCM & LBP surface texture diagnostics
3. Botanical wood species context and application guidance

Visual Quality Grades:
- Visual Grade A (Select / Clear)      : Score >= 85.0, <= 1 minor defect, 0 critical defects, area < 1%
- Visual Grade B (Commercial / Standard): Score 65.0 - 84.9, sound defects allowed, area < 4%
- Visual Grade C (Utility / Rustic)    : Score 40.0 - 64.9, multiple defects/cracks, area 4% - 10%
- Visual Grade Reject (Unusable)       : Score < 40.0 or triggered hard rejection safety check

Disclaimer:
This module performs a 2D visual surface heuristic assessment. It does NOT constitute
an official certified lumber stamp (e.g. NHLA / EN 1310) or guaranteed mechanical stress rating.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np


# Official 8 Defect Class Names and Indices
DEFECT_CLASS_NAMES = {
    0: "Quartzity",
    1: "Live_Knot",
    2: "Marrow",
    3: "Resin",
    4: "Dead_Knot",
    5: "Knot_with_crack",
    6: "Knot_missing",
    7: "Crack",
}

# Defect Severity Hierarchy & Base Deductions (Points per defect instance)
DEFECT_SEVERITY_CONFIG = {
    # Tier 1: Critical Structural Defects (High Severity: 20 - 25 points)
    "Crack": {"tier": 1, "category": "Critical Structural", "base_deduction": 25.0, "class_id": 7},
    "Knot_with_crack": {"tier": 1, "category": "Critical Structural", "base_deduction": 25.0, "class_id": 5},
    "Knot_missing": {"tier": 1, "category": "Critical Structural", "base_deduction": 22.0, "class_id": 6},
    "Dead_Knot": {"tier": 1, "category": "Critical Structural", "base_deduction": 20.0, "class_id": 4},
    # Tier 2: Moderate / Aesthetic & Secondary Defects (Medium Severity: 8 - 12 points)
    "Live_Knot": {"tier": 2, "category": "Moderate Aesthetic", "base_deduction": 10.0, "class_id": 1},
    "Resin": {"tier": 2, "category": "Moderate Aesthetic", "base_deduction": 8.0, "class_id": 3},
    # Tier 3: Minor / Superficial Defects (Low Severity: 3 - 5 points)
    "Marrow": {"tier": 3, "category": "Minor Superficial", "base_deduction": 4.0, "class_id": 2},
    "Quartzity": {"tier": 3, "category": "Minor Superficial", "base_deduction": 3.0, "class_id": 0},
}


def compute_bounding_box_union_area(
    boxes: List[Dict[str, Any]],
    img_width: int,
    img_height: int,
    grid_res: int = 1000,
) -> float:
    """
    Computes the normalized area ratio of the geometric union of all bounding boxes,
    preventing double-counting of overlapping detected regions.

    Parameters:
        boxes (list): List of detection dictionaries containing 'bbox_pixel' or 'bbox_normalized'.
        img_width (int): Image width in pixels.
        img_height (int): Image height in pixels.
        grid_res (int): Resolution of discrete sampling grid for union calculation.

    Returns:
        float: Normalized union area fraction in [0.0, 1.0].
    """
    if not boxes or img_width <= 0 or img_height <= 0:
        return 0.0

    # Create boolean 2D occupancy grid
    # Scale grid resolution proportionally to preserve aspect ratio
    aspect = img_width / max(1, img_height)
    if aspect >= 1.0:
        gw = grid_res
        gh = max(1, int(round(grid_res / aspect)))
    else:
        gh = grid_res
        gw = max(1, int(round(grid_res * aspect)))

    grid = np.zeros((gh, gw), dtype=bool)

    for b in boxes:
        if "bbox_normalized" in b:
            norm = b["bbox_normalized"]
            xc, yc, w, h = norm["x_center"], norm["y_center"], norm["width"], norm["height"]
            x1 = max(0, int((xc - w / 2.0) * gw))
            x2 = min(gw, int((xc + w / 2.0) * gw))
            y1 = max(0, int((yc - h / 2.0) * gh))
            y2 = min(gh, int((yc + h / 2.0) * gh))
        elif "bbox_pixel" in b:
            px = b["bbox_pixel"]
            x1 = max(0, int((px["xmin"] / img_width) * gw))
            x2 = min(gw, int((px["xmax"] / img_width) * gw))
            y1 = max(0, int((px["ymin"] / img_height) * gh))
            y2 = min(gh, int((px["ymax"] / img_height) * gh))
        else:
            continue

        if x2 > x1 and y2 > y1:
            grid[y1:y2, x1:x2] = True

    occupied_pixels = np.count_nonzero(grid)
    total_grid_pixels = gw * gh
    return float(occupied_pixels / total_grid_pixels)


class WoodQualityAssessor:
    """
    Core rule-based visual quality assessment engine for wood planks.
    """

    def __init__(
        self,
        base_score: float = 100.0,
        area_slope: float = 400.0,
        max_area_penalty: float = 40.0,
        grade_a_threshold: float = 85.0,
        grade_b_threshold: float = 65.0,
        grade_c_threshold: float = 40.0,
    ):
        self.base_score = base_score
        self.area_slope = area_slope
        self.max_area_penalty = max_area_penalty
        self.grade_a_threshold = grade_a_threshold
        self.grade_b_threshold = grade_b_threshold
        self.grade_c_threshold = grade_c_threshold

    def calculate_defect_penalties(
        self, detections: List[Dict[str, Any]]
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Calculates individual defect severity deductions based on defect category.
        """
        total_defect_deduction = 0.0
        itemized_defects = []

        for det in detections:
            c_name = det.get("class_name", "Unknown")
            c_id = det.get("class_id", -1)
            conf = det.get("confidence", 0.0)
            bbox_px = det.get("bbox_pixel", {})
            bbox_norm = det.get("bbox_normalized", {})

            cfg = DEFECT_SEVERITY_CONFIG.get(
                c_name,
                {"tier": 2, "category": "Unclassified", "base_deduction": 10.0, "class_id": c_id},
            )

            deduction = float(cfg["base_deduction"])
            total_defect_deduction += deduction

            itemized_defects.append({
                "class_name": c_name,
                "class_id": c_id,
                "severity_tier": cfg["tier"],
                "severity_category": cfg["category"],
                "confidence": conf,
                "deduction_points": deduction,
                "bbox_pixel": bbox_px,
                "bbox_normalized": bbox_norm,
            })

        return total_defect_deduction, itemized_defects

    def calculate_density_penalty(self, defect_count: int) -> float:
        """
        Computes defect clustering penalty for planks with high defect density.
        """
        if defect_count <= 2:
            return 0.0
        elif defect_count <= 4:
            return 5.0
        else:
            return 15.0

    def calculate_area_penalty(self, union_area_ratio: float) -> float:
        """
        Computes normalized bounding-box union area penalty:
        P_area = min(40.0, 400.0 * union_area_ratio)
        """
        return min(self.max_area_penalty, float(self.area_slope * union_area_ratio))

    def evaluate_texture_diagnostics(
        self, texture_features: Optional[Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Evaluates GLCM and LBP surface texture features as diagnostic descriptors.
        """
        if not texture_features:
            return {
                "available": False,
                "texture_modifier_points": 0.0,
                "grain_contrast_descriptor": "Not Available",
                "surface_uniformity_descriptor": "Not Available",
                "homogeneity_val": None,
                "contrast_val": None,
                "entropy_val": None,
            }

        homogeneity = float(texture_features.get("glcm_homogeneity_mean", 0.25))
        contrast = float(texture_features.get("glcm_contrast_mean", 100.0))
        entropy = float(texture_features.get("lbp_histogram_entropy", 2.4))
        uniform_ratio = float(texture_features.get("lbp_uniform_ratio", 0.97))

        # Grain Contrast Descriptor
        if contrast < 45.0:
            contrast_desc = "Fine & Subtle Grain (Low Contrast)"
        elif contrast < 150.0:
            contrast_desc = "Standard Distinct Grain (Medium Contrast)"
        else:
            contrast_desc = "Bold / Prominent Growth Rings (High Contrast)"

        # Surface Uniformity Descriptor
        if homogeneity >= 0.30 and entropy <= 2.30:
            uniformity_desc = "High Micro-Texture Regularity (Smooth Grain Structure)"
            mod_points = 1.0
        elif homogeneity < 0.15 or entropy >= 2.65:
            uniformity_desc = "Complex / Irregular Micro-Texture (Varied Grain Structure)"
            mod_points = -1.0
        else:
            uniformity_desc = "Typical Surface Uniformity"
            mod_points = 0.0

        return {
            "available": True,
            "texture_modifier_points": mod_points,
            "grain_contrast_descriptor": contrast_desc,
            "surface_uniformity_descriptor": uniformity_desc,
            "homogeneity_val": round(homogeneity, 4),
            "contrast_val": round(contrast, 2),
            "entropy_val": round(entropy, 4),
            "lbp_uniform_ratio": round(uniform_ratio, 4),
        }

    def check_hard_rejection_triggers(
        self,
        union_area_ratio: float,
        itemized_defects: List[Dict[str, Any]],
        img_width: int,
        img_height: int,
    ) -> Tuple[bool, List[str]]:
        """
        Evaluates structural safety gating conditions that immediately trigger Grade Reject.
        """
        triggers = []

        # 1. Total bounding-box defect union area exceeds 10%
        if union_area_ratio >= 0.10:
            triggers.append(
                f"Defect coverage excessive ({union_area_ratio*100:.1f}% >= 10.0% plank area limit)"
            )

        # 2. Catastrophic continuous crack spanning > 40% of image dimension
        for d in itemized_defects:
            if d["class_name"] == "Crack":
                px = d["bbox_pixel"]
                w_span = (px.get("xmax", 0) - px.get("xmin", 0)) / max(1, img_width)
                h_span = (px.get("ymax", 0) - px.get("ymin", 0)) / max(1, img_height)
                if w_span >= 0.40 or h_span >= 0.40:
                    max_span = max(w_span, h_span) * 100
                    triggers.append(
                        f"Catastrophic continuous crack detected ({max_span:.1f}% span >= 40% plank dimension)"
                    )
                    break

        # 3. Large missing knot void (> 4% of total plank area)
        for d in itemized_defects:
            if d["class_name"] == "Knot_missing":
                norm = d["bbox_normalized"]
                area_fraction = norm.get("width", 0) * norm.get("height", 0)
                if area_fraction >= 0.04:
                    triggers.append(
                        f"Severe missing knot void detected ({area_fraction*100:.1f}% >= 4.0% plank area limit)"
                    )
                    break

        is_rejected = len(triggers) > 0
        return is_rejected, triggers

    def assign_visual_grade(
        self,
        final_score: float,
        defect_count: int,
        union_area_ratio: float,
        itemized_defects: List[Dict[str, Any]],
        is_hard_rejected: bool,
    ) -> Tuple[str, str, str]:
        """
        Assigns categorical Visual Grade (A, B, C, Reject) based on score and structural criteria.
        """
        critical_count = sum(1 for d in itemized_defects if d["severity_tier"] == 1)
        moderate_count = sum(1 for d in itemized_defects if d["severity_tier"] == 2)
        minor_count = sum(1 for d in itemized_defects if d["severity_tier"] == 3)

        if is_hard_rejected or final_score < self.grade_c_threshold:
            grade = "Reject"
            title = "Visual Grade Reject (Unusable / Structural Hazard)"
            reason = (
                "Board exhibits critical defects, extensive defect coverage (>= 10%), "
                "or structural fissures making it unsuitable for furniture construction without discarding."
            )
        elif (
            final_score >= self.grade_a_threshold
            and critical_count == 0
            and moderate_count == 0
            and defect_count <= 1
            and union_area_ratio < 0.01
        ):
            grade = "A"
            title = "Visual Grade A (Select / Clear Grade)"
            reason = (
                "Flawless or near-flawless surface with zero critical or moderate defects "
                "and negligible surface coverage (< 1%). Ideal for visible luxury tabletops and fine furniture."
            )
        elif final_score >= self.grade_b_threshold and union_area_ratio < 0.04:
            grade = "B"
            title = "Visual Grade B (Commercial / Standard Grade)"
            reason = (
                "Standard commercial quality with sound, minor, or moderate defects (such as live knots or resin) "
                "and low total area coverage (< 4%). Ideal for general cabinetry, chairs, and side panels."
            )
        else:
            grade = "C"
            title = "Visual Grade C (Utility / Rustic Grade)"
            reason = (
                "Contains noticeable knots, small fissures, or moderate defect coverage (4% - 10%). "
                "Suitable for rustic aesthetics, hidden internal framing, sub-flooring, or secondary backing."
            )

        return grade, title, reason

    def generate_species_context(
        self,
        species_name: Optional[str],
        grade: str,
        itemized_defects: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generates species-informed woodworking context and application notes without altering physical defect scores.
        """
        if not species_name or species_name.lower() == "unknown":
            return {
                "species_identified": "Not Specified",
                "species_notes": "Species context not provided; grading is based purely on universal visual defect rules.",
                "furniture_suitability": "General woodworking based on visual grade tier.",
            }

        sp = species_name.strip().lower()
        live_knot_count = sum(1 for d in itemized_defects if d["class_name"] == "Live_Knot")

        if sp == "pine":
            notes = (
                "Pine (Softwood): Natural sound live knots are widely accepted as authentic character marks in "
                "rustic pine furniture and wall cladding. While visual grade follows defect metrics, sound live knots "
                "do not compromise traditional rustic pine styling."
            )
            suitability = (
                "Rustic pine dining tables, country dressers, children's bedroom furniture, architectural paneling."
                if grade in ["A", "B", "C"]
                else "Unusable for furniture framing."
            )
        elif sp in ["mahogany", "walnut"]:
            notes = (
                f"{sp.capitalize()} (Premium Hardwood): Valued commercially for uniform grain clarity and rich finish. "
                "Knots and surface voids are considered serious downgrades for high-end cabinetry."
            )
            suitability = (
                "Luxury executive desks, heirloom dining tables, architectural millwork, fine musical instruments."
                if grade in ["A", "B"]
                else "Utility joinery or secondary structural parts."
            )
        elif sp == "oak":
            notes = (
                "Oak (Ring-Porous Hardwood): Characterized by bold, distinct annual growth rings and prominent ray flecks. "
                "High natural surface grain contrast is a hallmark of oak and not a defect."
            )
            suitability = (
                "Heavy-duty dining furniture, solid wood flooring, structural cabinetry, traditional cabinetry."
                if grade in ["A", "B"]
                else "Sub-structures or rustic indoor/outdoor furnishings."
            )
        elif sp == "sheesham":
            notes = (
                "Sheesham / Indian Rosewood: Known for dramatic color contrasts between dark heartwood and light sapwood. "
                "Color variations are natural species traits."
            )
            suitability = (
                "Solid wood artisan furniture, coffee tables, ornate cabinetry, carved decorative items."
                if grade in ["A", "B"]
                else "Secondary internal components."
            )
        else:
            notes = f"Species: {species_name.capitalize()}. Standard hardwood/softwood visual inspection criteria applied."
            suitability = "General furniture construction according to visual grade tier."

        return {
            "species_identified": species_name.capitalize(),
            "species_notes": notes,
            "furniture_suitability": suitability,
        }

    def assess_wood_quality(
        self,
        detections: List[Dict[str, Any]],
        img_width: int,
        img_height: int,
        texture_features: Optional[Dict[str, float]] = None,
        species_name: Optional[str] = None,
        species_confidence: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes the full visual quality assessment pipeline.

        Returns:
            dict: Comprehensive structured assessment results.
        """
        # 1. Defect Severity Deductions
        defect_count = len(detections)
        defect_deduction, itemized_defects = self.calculate_defect_penalties(detections)

        # 2. Normalized Bounding-Box Union Area & Area Penalty
        union_area_ratio = compute_bounding_box_union_area(detections, img_width, img_height)
        area_penalty = self.calculate_area_penalty(union_area_ratio)

        # 3. Defect Density Penalty
        density_penalty = self.calculate_density_penalty(defect_count)

        # 4. Texture Diagnostics & Modifier
        texture_diag = self.evaluate_texture_diagnostics(texture_features)
        texture_modifier = texture_diag["texture_modifier_points"]

        # 5. Composite Quality Score
        raw_score = self.base_score - defect_deduction - area_penalty - density_penalty + texture_modifier
        final_score = float(np.clip(raw_score, 0.0, 100.0))

        # 6. Hard Rejection Checks
        is_hard_rejected, hard_reject_reasons = self.check_hard_rejection_triggers(
            union_area_ratio, itemized_defects, img_width, img_height
        )

        # 7. Visual Grade Assignment
        grade_letter, grade_title, grade_reason = self.assign_visual_grade(
            final_score, defect_count, union_area_ratio, itemized_defects, is_hard_rejected
        )

        # 8. Species Application Context
        species_context = self.generate_species_context(species_name, grade_letter, itemized_defects)

        return {
            "quality_score": round(final_score, 2),
            "visual_grade": grade_letter,
            "grade_title": grade_title,
            "grade_explanation": grade_reason,
            "is_hard_rejected": is_hard_rejected,
            "hard_rejection_reasons": hard_reject_reasons,
            "scoring_breakdown": {
                "base_score": self.base_score,
                "defect_severity_deduction": round(defect_deduction, 2),
                "bbox_union_area_penalty": round(area_penalty, 2),
                "defect_density_penalty": round(density_penalty, 2),
                "texture_modifier_points": round(texture_modifier, 2),
                "raw_calculated_score": round(raw_score, 2),
            },
            "defect_summary": {
                "total_defects_detected": defect_count,
                "normalized_bbox_union_area_ratio": round(union_area_ratio, 4),
                "normalized_bbox_union_area_percent": round(union_area_ratio * 100, 2),
                "tier1_critical_count": sum(1 for d in itemized_defects if d["severity_tier"] == 1),
                "tier2_moderate_count": sum(1 for d in itemized_defects if d["severity_tier"] == 2),
                "tier3_minor_count": sum(1 for d in itemized_defects if d["severity_tier"] == 3),
                "itemized_defects": itemized_defects,
            },
            "texture_diagnostics": texture_diag,
            "species_context": species_context,
            "disclaimer": (
                "Visual Surface Quality Assessment based on 2D image analysis. "
                "Not a certified commercial lumber grading stamp or mechanical strength rating."
            ),
        }
