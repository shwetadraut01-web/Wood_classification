"""
Module 4: Explainable Furniture Recommendation Engine
=====================================================
Synthesizes wood species classification (Module 1), localized defect detections
(Module 2), and visual surface quality assessment (Module 3) into transparent,
explainable furniture and woodworking recommendations.

Supported Categories (8):
1. Dining Table
2. Coffee Table
3. Chair / Seating
4. Bed Frame
5. Cabinet / Wardrobe
6. Bookshelf / Shelving
7. Executive Desk
8. Decorative / Accent

Supported Species (5):
- Oak, Pine, Walnut, Sheesham, Mahogany

Suitability Tiers:
- Highly Suitable       : Score >= 80.0
- Suitable              : Score 65.0 - 79.9
- Conditionally Suitable: Score 45.0 - 64.9
- Unsuitable            : Score < 45.0 (or Hard Rejection / Grade Reject)

Disclaimer:
This module provides visual and woodworking application guidance based on 2D image analysis.
It does NOT constitute a certified structural engineering calculation or guaranteed load rating.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np


# Standard 8 Furniture Categories
FURNITURE_CATEGORIES = [
    "Dining Table",
    "Coffee Table",
    "Chair / Seating",
    "Bed Frame",
    "Cabinet / Wardrobe",
    "Bookshelf / Shelving",
    "Executive Desk",
    "Decorative / Accent",
]

# Supported Botanical Species
SUPPORTED_SPECIES = [
    "Oak",
    "Pine",
    "Walnut",
    "Sheesham",
    "Mahogany",
]

# Baseline Species-to-Furniture Affinity Matrix (Scores out of 100)
# Derived from general woodworking domain knowledge (USDA Wood Handbook / standard furniture craft)
SPECIES_AFFINITY_MATRIX: Dict[str, Dict[str, float]] = {
    "oak": {
        "Dining Table": 95.0,
        "Coffee Table": 85.0,
        "Chair / Seating": 95.0,
        "Bed Frame": 90.0,
        "Cabinet / Wardrobe": 88.0,
        "Bookshelf / Shelving": 92.0,
        "Executive Desk": 90.0,
        "Decorative / Accent": 85.0,
    },
    "pine": {
        "Dining Table": 75.0,
        "Coffee Table": 90.0,
        "Chair / Seating": 70.0,
        "Bed Frame": 88.0,
        "Cabinet / Wardrobe": 80.0,
        "Bookshelf / Shelving": 82.0,
        "Executive Desk": 65.0,
        "Decorative / Accent": 92.0,
    },
    "walnut": {
        "Dining Table": 96.0,
        "Coffee Table": 92.0,
        "Chair / Seating": 90.0,
        "Bed Frame": 88.0,
        "Cabinet / Wardrobe": 94.0,
        "Bookshelf / Shelving": 88.0,
        "Executive Desk": 98.0,
        "Decorative / Accent": 88.0,
    },
    "sheesham": {
        "Dining Table": 95.0,
        "Coffee Table": 92.0,
        "Chair / Seating": 92.0,
        "Bed Frame": 94.0,
        "Cabinet / Wardrobe": 90.0,
        "Bookshelf / Shelving": 88.0,
        "Executive Desk": 88.0,
        "Decorative / Accent": 94.0,
    },
    "mahogany": {
        "Dining Table": 94.0,
        "Coffee Table": 90.0,
        "Chair / Seating": 88.0,
        "Bed Frame": 86.0,
        "Cabinet / Wardrobe": 96.0,
        "Bookshelf / Shelving": 86.0,
        "Executive Desk": 98.0,
        "Decorative / Accent": 90.0,
    },
}

DEFAULT_SPECIES_AFFINITY = 80.0

# Category-Specific Incompatible Defect Deductions (Points per defect instance)
# Documented project engineering assumptions based on functional furniture mechanics
DEFECT_INCOMPATIBILITY_RULES: Dict[str, Dict[str, float]] = {
    "Dining Table": {
        "Crack": 20.0,
        "Knot_with_crack": 20.0,
        "Knot_missing": 18.0,
        "Dead_Knot": 8.0,
        "Resin": 5.0,
        "Live_Knot": 4.0,
        "Marrow": 2.0,
        "Quartzity": 1.0,
    },
    "Coffee Table": {
        "Crack": 6.0,
        "Knot_with_crack": 6.0,
        "Knot_missing": 6.0,
        "Dead_Knot": 3.0,
        "Resin": 2.0,
        "Live_Knot": 0.0,  # Live knots welcomed in rustic/casual coffee tables
        "Marrow": 1.0,
        "Quartzity": 0.0,
    },
    "Chair / Seating": {
        "Crack": 20.0,
        "Knot_with_crack": 20.0,
        "Dead_Knot": 14.0,
        "Knot_missing": 12.0,
        "Resin": 5.0,
        "Live_Knot": 0.0,
        "Marrow": 2.0,
        "Quartzity": 0.0,
    },
    "Bed Frame": {
        "Crack": 12.0,
        "Knot_with_crack": 12.0,
        "Knot_missing": 6.0,
        "Dead_Knot": 3.0,
        "Resin": 2.0,
        "Live_Knot": 0.0,
        "Marrow": 1.0,
        "Quartzity": 0.0,
    },
    "Cabinet / Wardrobe": {
        "Crack": 12.0,
        "Knot_with_crack": 12.0,
        "Knot_missing": 12.0,
        "Resin": 10.0,  # Bleeds through paint & lacquer
        "Dead_Knot": 8.0,
        "Live_Knot": 4.0,
        "Marrow": 2.0,
        "Quartzity": 1.0,
    },
    "Bookshelf / Shelving": {
        "Crack": 20.0,
        "Knot_with_crack": 20.0,
        "Knot_missing": 6.0,
        "Dead_Knot": 3.0,
        "Resin": 2.0,
        "Live_Knot": 0.0,
        "Marrow": 2.0,
        "Quartzity": 0.0,
    },
    "Executive Desk": {
        "Crack": 20.0,
        "Knot_with_crack": 20.0,
        "Knot_missing": 18.0,
        "Dead_Knot": 14.0,
        "Resin": 10.0,
        "Live_Knot": 8.0,  # Disrupts smooth writing surface
        "Quartzity": 4.0,  # Hard mineral ridges disrupt writing
        "Marrow": 2.0,
    },
    "Decorative / Accent": {
        "Crack": 6.0,
        "Knot_with_crack": 6.0,
        "Knot_missing": 3.0,
        "Dead_Knot": 3.0,
        "Resin": 2.0,
        "Live_Knot": 0.0,
        "Marrow": 0.0,
        "Quartzity": 0.0,
    },
}

# Category-Specific Bounding-Box Area Sensitivity Multipliers (Slope and Max Penalty)
CATEGORY_AREA_SENSITIVITY: Dict[str, Tuple[float, float]] = {
    "Dining Table": (200.0, 25.0),
    "Executive Desk": (200.0, 25.0),
    "Cabinet / Wardrobe": (150.0, 15.0),
    "Chair / Seating": (150.0, 15.0),
    "Bookshelf / Shelving": (100.0, 12.0),
    "Bed Frame": (100.0, 12.0),
    "Coffee Table": (50.0, 8.0),
    "Decorative / Accent": (50.0, 8.0),
}


class FurnitureRecommender:
    """
    Rule-based, explainable recommendation engine mapping wood analysis metrics
    to practical furniture and woodworking applications.
    """

    def __init__(
        self,
        categories: Optional[List[str]] = None,
        species_matrix: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.categories = categories or list(FURNITURE_CATEGORIES)
        self.species_matrix = species_matrix or SPECIES_AFFINITY_MATRIX

    def get_species_affinity(self, species_name: Optional[str], category_name: str) -> float:
        """
        Retrieves baseline species affinity score for a given category.
        """
        if not species_name:
            return DEFAULT_SPECIES_AFFINITY

        sp_key = species_name.strip().lower()
        sp_dict = self.species_matrix.get(sp_key, {})
        return float(sp_dict.get(category_name, DEFAULT_SPECIES_AFFINITY))

    def calculate_defect_incompatibility_penalty(
        self, category_name: str, itemized_defects: List[Dict[str, Any]]
    ) -> float:
        """
        Computes application-specific defect incompatibility deductions.
        """
        rules = DEFECT_INCOMPATIBILITY_RULES.get(category_name, {})
        total_incomp_penalty = 0.0

        for d in itemized_defects:
            c_name = d.get("class_name", "")
            penalty = rules.get(c_name, 0.0)
            total_incomp_penalty += penalty

        return float(total_incomp_penalty)

    def calculate_area_sensitivity_penalty(
        self, category_name: str, union_area_ratio: float
    ) -> float:
        """
        Computes application-specific bounding-box union area sensitivity penalty.
        """
        slope, max_cap = CATEGORY_AREA_SENSITIVITY.get(category_name, (100.0, 15.0))
        return float(min(max_cap, slope * union_area_ratio))

    def calculate_suitability(
        self,
        category_name: str,
        quality_score: float,
        visual_grade: str,
        species_name: Optional[str],
        itemized_defects: List[Dict[str, Any]],
        union_area_ratio: float,
        is_hard_rejected: bool = False,
    ) -> Tuple[float, str]:
        """
        Calculates continuous suitability score (0.0 - 100.0) and assigns suitability tier.
        """
        if category_name not in self.categories:
            raise ValueError(
                f"Unknown furniture category '{category_name}'. Supported categories: {self.categories}"
            )

        # 1. Hard Rejection / Grade Reject Gating
        if visual_grade == "Reject" or is_hard_rejected:
            return 0.0, "Unsuitable"

        # 2. Base Components
        species_base = self.get_species_affinity(species_name, category_name)
        quality_factor = max(0.0, min(100.0, quality_score)) / 100.0

        scaled_base = species_base * quality_factor

        # 3. Deductions
        defect_incomp = self.calculate_defect_incompatibility_penalty(category_name, itemized_defects)
        area_penalty = self.calculate_area_sensitivity_penalty(category_name, union_area_ratio)

        # 4. Composite Suitability Score
        raw_score = scaled_base - defect_incomp - area_penalty
        final_score = float(np.clip(raw_score, 0.0, 100.0))

        # 5. Suitability Tier Assignment
        if final_score >= 80.0:
            tier = "Highly Suitable"
        elif final_score >= 65.0:
            tier = "Suitable"
        elif final_score >= 45.0:
            tier = "Conditionally Suitable"
        else:
            tier = "Unsuitable"

        return round(final_score, 1), tier

    def generate_explanation(
        self,
        category_name: str,
        score: float,
        tier: str,
        species_name: Optional[str],
        visual_grade: str,
        itemized_defects: List[Dict[str, Any]],
        union_area_ratio: float,
        is_hard_rejected: bool = False,
    ) -> Dict[str, Any]:
        """
        Generates structured, human-interpretable reasoning (positive factors, advisories, risks).
        """
        positive_factors: List[str] = []
        warnings_advisories: List[str] = []
        unsuitability_reasons: List[str] = []

        sp_label = species_name.capitalize() if species_name and species_name.lower() != "unknown" else "General Timber"

        # Grade Reject Explanations
        if visual_grade == "Reject" or is_hard_rejected:
            unsuitability_reasons.append(
                "Timber exhibits Visual Grade Reject with critical structural flaws or excessive defect coverage."
            )
            unsuitability_reasons.append(
                f"Unsuitable for '{category_name}' because compromised timber cannot reliably support structural or functional loads."
            )
            return {
                "category": category_name,
                "score": score,
                "tier": tier,
                "positive_factors": positive_factors,
                "warnings_advisories": warnings_advisories,
                "unsuitability_reasons": unsuitability_reasons,
                "summary": f"Unsuitable for {category_name} due to structural safety rejection.",
            }

        # 1. Positive Factors (✓)
        if visual_grade == "A":
            positive_factors.append(f"Visual Grade A (Clear / Select): Exceptional surface clarity and planarity.")
        elif visual_grade == "B":
            positive_factors.append(f"Visual Grade B (Commercial / Standard): Well-suited for standard furniture manufacturing.")

        species_base = self.get_species_affinity(species_name, category_name)
        if species_base >= 90.0:
            positive_factors.append(f"{sp_label} is a traditional, premier species choice for {category_name}.")
        elif species_base >= 80.0:
            positive_factors.append(f"{sp_label} possesses good mechanical and aesthetic compatibility with {category_name}.")

        if len(itemized_defects) == 0:
            positive_factors.append("Zero localized defects detected on the evaluated surface.")
        elif all(d["severity_tier"] == 3 for d in itemized_defects):
            positive_factors.append("Only minor superficial character marks detected with negligible mechanical impact.")

        # 2. Application-Specific Warnings & Advisories (⚠)
        has_crack = any(d["class_name"] in ["Crack", "Knot_with_crack"] for d in itemized_defects)
        has_missing_knot = any(d["class_name"] == "Knot_missing" for d in itemized_defects)
        has_resin = any(d["class_name"] == "Resin" for d in itemized_defects)
        has_live_knot = any(d["class_name"] == "Live_Knot" for d in itemized_defects)

        if category_name in ["Dining Table", "Executive Desk"]:
            if has_live_knot:
                warnings_advisories.append("Live knots create localized texture variations; may require epoxy leveling for a mirror-flat worktop.")
            if has_resin:
                warnings_advisories.append("Resin pockets must be thoroughly sealed to prevent bleed-through under high-gloss finishes.")
            warnings_advisories.append("Apply a protective topcoat (polyurethane / hardwax-oil) to resist moisture and surface abrasion.")

        elif category_name == "Chair / Seating":
            if has_crack:
                warnings_advisories.append("Do not place sections with hairline checks in slender chair legs or high-stress tenon joints.")
            warnings_advisories.append("Ensure grain orientation runs parallel to leg axes for maximum bending strength.")

        elif category_name == "Bookshelf / Shelving":
            if sp_label.lower() == "pine":
                warnings_advisories.append("Softwood shelving: Limit unsupported shelf span to 70–80 cm to prevent long-term sag.")
            if has_crack:
                warnings_advisories.append("Avoid placing defect zones at the center of shelf spans where bending moment is highest.")

        elif category_name in ["Coffee Table", "Decorative / Accent"]:
            if has_live_knot:
                positive_factors.append("Natural live knots add desirable rustic farmhouse character and warmth.")
            warnings_advisories.append("Sand edges smoothly and seal character knots with clear finish.")

        elif category_name == "Cabinet / Wardrobe":
            if has_resin:
                warnings_advisories.append("Shellac-based primer recommended over resin pockets prior to painting or lacquering.")

        # 3. Unsuitability / Risk Factors (✗)
        if has_crack and category_name in ["Dining Table", "Executive Desk", "Chair / Seating", "Bookshelf / Shelving"]:
            unsuitability_reasons.append("Detected crack weakens structural span continuity or disrupts continuous writing/dining surface.")

        if has_missing_knot and category_name in ["Executive Desk", "Dining Table", "Cabinet / Wardrobe"]:
            unsuitability_reasons.append("Missing knot void leaves a physical hole incompatible with smooth tabletop or door facades.")

        if union_area_ratio > 0.05 and category_name in ["Executive Desk", "Dining Table"]:
            unsuitability_reasons.append(f"High defect surface coverage ({union_area_ratio*100:.1f}%) reduces clear cutting yield for broad worktops.")

        if tier == "Unsuitable" and len(unsuitability_reasons) == 0:
            unsuitability_reasons.append(f"Low composite score ({score:.1f}/100) falls below practical threshold for {category_name}.")

        # Generate summary string
        if tier == "Highly Suitable":
            summary = f"Highly recommended for {category_name}. High visual quality and strong species alignment."
        elif tier == "Suitable":
            summary = f"Well-suited for {category_name} with standard woodworking craftsmanship."
        elif tier == "Conditionally Suitable":
            summary = f"Conditionally suitable for {category_name}; recommended for rustic styling or requires cutting around defects."
        else:
            summary = f"Not recommended for {category_name} due to defect interference or species mismatch."

        return {
            "category": category_name,
            "score": score,
            "tier": tier,
            "positive_factors": positive_factors,
            "warnings_advisories": warnings_advisories,
            "unsuitability_reasons": unsuitability_reasons,
            "summary": summary,
        }

    def evaluate_all_categories(
        self,
        quality_assessment_result: Dict[str, Any],
        species_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates all 8 candidate furniture categories for a given quality assessment result.
        """
        qa = quality_assessment_result.get("quality_assessment", quality_assessment_result)
        quality_score = float(qa.get("quality_score", 0.0))
        visual_grade = str(qa.get("visual_grade", "Reject"))
        is_hard_rejected = bool(qa.get("is_hard_rejected", False))

        ds = qa.get("defect_summary", {})
        itemized_defects = ds.get("itemized_defects", [])
        union_area_ratio = float(ds.get("normalized_bbox_union_area_ratio", 0.0))

        # Resolve species
        sp = species_name
        if not sp:
            sp_ctx = qa.get("species_context", {})
            sp = sp_ctx.get("species_identified", None)

        evaluated = []
        for cat in self.categories:
            score, tier = self.calculate_suitability(
                category_name=cat,
                quality_score=quality_score,
                visual_grade=visual_grade,
                species_name=sp,
                itemized_defects=itemized_defects,
                union_area_ratio=union_area_ratio,
                is_hard_rejected=is_hard_rejected,
            )

            explanation = self.generate_explanation(
                category_name=cat,
                score=score,
                tier=tier,
                species_name=sp,
                visual_grade=visual_grade,
                itemized_defects=itemized_defects,
                union_area_ratio=union_area_ratio,
                is_hard_rejected=is_hard_rejected,
            )

            evaluated.append(explanation)

        return evaluated

    def recommend_top3(
        self,
        quality_assessment_result: Dict[str, Any],
        species_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mode A: Ranks all categories and returns the Top 3 recommended applications.
        """
        qa = quality_assessment_result.get("quality_assessment", quality_assessment_result)
        visual_grade = str(qa.get("visual_grade", "Reject"))
        is_hard_rejected = bool(qa.get("is_hard_rejected", False))

        # If Grade Reject, return zero recommendations
        if visual_grade == "Reject" or is_hard_rejected:
            return {
                "mode": "Mode A (Automatic Top-3 Recommendations)",
                "visual_grade": visual_grade,
                "quality_score": float(qa.get("quality_score", 0.0)),
                "species_identified": species_name or qa.get("species_context", {}).get("species_identified", "Not Specified"),
                "total_recommended": 0,
                "recommendations": [],
                "safety_advisory": (
                    "NO SUITABLE FURNITURE APPLICATIONS: Timber was assigned Visual Grade Reject "
                    "due to critical structural flaws (severe cracks, missing voids, or excessive defect coverage). "
                    "Not safe for load-bearing furniture construction."
                ),
            }

        all_evaluated = self.evaluate_all_categories(quality_assessment_result, species_name=species_name)

        # Filter out Unsuitable categories (score < 45.0)
        qualifying = [item for item in all_evaluated if item["score"] >= 45.0]

        # Sort descending by score; break ties using category index (stable order)
        qualifying.sort(key=lambda x: x["score"], reverse=True)

        top3 = qualifying[:3]

        return {
            "mode": "Mode A (Automatic Top-3 Recommendations)",
            "visual_grade": visual_grade,
            "quality_score": float(qa.get("quality_score", 0.0)),
            "species_identified": species_name or qa.get("species_context", {}).get("species_identified", "Not Specified"),
            "total_recommended": len(top3),
            "recommendations": top3,
            "safety_advisory": (
                "Recommendations are visual and woodworking guidance derived from 2D image analysis. "
                "Ensure proper kiln drying and joinery execution."
            ),
        }

    def evaluate_target(
        self,
        category_name: str,
        quality_assessment_result: Dict[str, Any],
        species_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mode B: Evaluates suitability for a specific user-selected furniture category.
        """
        if category_name not in self.categories:
            # Case-insensitive match attempt
            matched = [c for c in self.categories if c.lower() == category_name.strip().lower()]
            if matched:
                category_name = matched[0]
            else:
                raise ValueError(
                    f"Invalid target category '{category_name}'. Must be one of: {self.categories}"
                )

        qa = quality_assessment_result.get("quality_assessment", quality_assessment_result)
        quality_score = float(qa.get("quality_score", 0.0))
        visual_grade = str(qa.get("visual_grade", "Reject"))
        is_hard_rejected = bool(qa.get("is_hard_rejected", False))

        ds = qa.get("defect_summary", {})
        itemized_defects = ds.get("itemized_defects", [])
        union_area_ratio = float(ds.get("normalized_bbox_union_area_ratio", 0.0))

        sp = species_name
        if not sp:
            sp_ctx = qa.get("species_context", {})
            sp = sp_ctx.get("species_identified", None)

        score, tier = self.calculate_suitability(
            category_name=category_name,
            quality_score=quality_score,
            visual_grade=visual_grade,
            species_name=sp,
            itemized_defects=itemized_defects,
            union_area_ratio=union_area_ratio,
            is_hard_rejected=is_hard_rejected,
        )

        explanation = self.generate_explanation(
            category_name=category_name,
            score=score,
            tier=tier,
            species_name=sp,
            visual_grade=visual_grade,
            itemized_defects=itemized_defects,
            union_area_ratio=union_area_ratio,
            is_hard_rejected=is_hard_rejected,
        )

        return {
            "mode": "Mode B (User-Targeted Furniture Evaluation)",
            "target_category": category_name,
            "suitability_score": score,
            "suitability_tier": tier,
            "visual_grade": visual_grade,
            "quality_score": quality_score,
            "species_identified": sp or "Not Specified",
            "evaluation": explanation,
        }
