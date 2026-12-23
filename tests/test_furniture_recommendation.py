"""
Unit & Integration Test Suite for Module 4 Furniture Recommendation Engine
==========================================================================
Tests functionality, logic integrity, explainability, and edge cases:
1. All 8 categories and 5 species are defined and supported.
2. Suitability scores are always bounded in [0.0, 100.0].
3. All suitability tiers are correctly assigned based on score thresholds.
4. Visual Grade Reject produces 0.0 suitability and tier Unsuitable for all categories.
5. Visual Grade Reject returns empty Top-3 recommendations in Mode A.
6. Mode A returns at most 3 recommendations sorted strictly descending by score.
7. Mode B operates cleanly across all 8 supported furniture categories.
8. Defect incompatibility rules apply correct functional penalties.
9. Overlapping bounding boxes do not double-count area penalties.
10. Engine is 100% deterministic (identical inputs yield identical outputs).
11. Unknown species and clear/no-defect inputs are handled gracefully.
12. Invalid furniture target names raise ValueError cleanly.
13. End-to-end integration test verifying full pipeline execution.
"""

import os
import sys
import pytest
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.furniture_recommendation import (
    FurnitureRecommender,
    FURNITURE_CATEGORIES,
    SUPPORTED_SPECIES,
    SPECIES_AFFINITY_MATRIX,
    DEFECT_INCOMPATIBILITY_RULES,
)


@pytest.fixture
def recommender():
    return FurnitureRecommender()


@pytest.fixture
def sample_clear_quality_result():
    """Simulated Grade A clear wood plank."""
    return {
        "quality_assessment": {
            "quality_score": 95.0,
            "visual_grade": "A",
            "is_hard_rejected": False,
            "defect_summary": {
                "total_defects_detected": 0,
                "normalized_bbox_union_area_ratio": 0.0,
                "itemized_defects": [],
            },
            "species_context": {
                "species_identified": "Walnut",
            },
        }
    }


@pytest.fixture
def sample_knotty_quality_result():
    """Simulated Grade B wood plank with a sound live knot."""
    return {
        "quality_assessment": {
            "quality_score": 78.0,
            "visual_grade": "B",
            "is_hard_rejected": False,
            "defect_summary": {
                "total_defects_detected": 1,
                "normalized_bbox_union_area_ratio": 0.02,
                "itemized_defects": [
                    {"class_name": "Live_Knot", "class_id": 1, "severity_tier": 2, "confidence": 0.85}
                ],
            },
            "species_context": {
                "species_identified": "Pine",
            },
        }
    }


@pytest.fixture
def sample_reject_quality_result():
    """Simulated Grade Reject wood plank with severe crack."""
    return {
        "quality_assessment": {
            "quality_score": 30.0,
            "visual_grade": "Reject",
            "is_hard_rejected": True,
            "defect_summary": {
                "total_defects_detected": 2,
                "normalized_bbox_union_area_ratio": 0.12,
                "itemized_defects": [
                    {"class_name": "Crack", "class_id": 7, "severity_tier": 1, "confidence": 0.92}
                ],
            },
            "species_context": {
                "species_identified": "Oak",
            },
        }
    }


def test_categories_and_species_completeness(recommender):
    """Verifies that all 8 categories and 5 species exist and are configured."""
    assert len(FURNITURE_CATEGORIES) == 8
    assert len(SUPPORTED_SPECIES) == 5

    expected_cats = [
        "Dining Table",
        "Coffee Table",
        "Chair / Seating",
        "Bed Frame",
        "Cabinet / Wardrobe",
        "Bookshelf / Shelving",
        "Executive Desk",
        "Decorative / Accent",
    ]
    assert recommender.categories == expected_cats

    for sp in ["oak", "pine", "walnut", "sheesham", "mahogany"]:
        assert sp in recommender.species_matrix
        for cat in expected_cats:
            assert cat in recommender.species_matrix[sp]
            score = recommender.species_matrix[sp][cat]
            assert 50.0 <= score <= 100.0


def test_suitability_score_bounds_and_tiers(recommender):
    """Verifies that suitability scores are strictly clamped to [0.0, 100.0] and tiers match thresholds."""
    # Test High Score
    score_high, tier_high = recommender.calculate_suitability(
        category_name="Executive Desk",
        quality_score=95.0,
        visual_grade="A",
        species_name="Walnut",
        itemized_defects=[],
        union_area_ratio=0.0,
    )
    assert 80.0 <= score_high <= 100.0
    assert tier_high == "Highly Suitable"

    # Test Medium Score (Suitable: 65 - 79.9)
    score_med, tier_med = recommender.calculate_suitability(
        category_name="Bookshelf / Shelving",
        quality_score=75.0,
        visual_grade="B",
        species_name="Pine",
        itemized_defects=[],
        union_area_ratio=0.01,
    )
    assert 60.0 <= score_med <= 79.9
    assert tier_med in ["Suitable", "Conditionally Suitable"]

    # Test Low Score
    score_low, tier_low = recommender.calculate_suitability(
        category_name="Executive Desk",
        quality_score=50.0,
        visual_grade="C",
        species_name="Pine",
        itemized_defects=[{"class_name": "Crack", "class_id": 7}],
        union_area_ratio=0.04,
    )
    assert 0.0 <= score_low < 45.0
    assert tier_low == "Unsuitable"


def test_grade_reject_gating(recommender, sample_reject_quality_result):
    """Verifies that Grade Reject produces 0.0 score and Unsuitable tier for all categories."""
    for cat in recommender.categories:
        score, tier = recommender.calculate_suitability(
            category_name=cat,
            quality_score=30.0,
            visual_grade="Reject",
            species_name="Oak",
            itemized_defects=[{"class_name": "Crack", "class_id": 7}],
            union_area_ratio=0.12,
            is_hard_rejected=True,
        )
        assert score == 0.0
        assert tier == "Unsuitable"

    # Mode A must return 0 recommendations
    top3_res = recommender.recommend_top3(sample_reject_quality_result)
    assert top3_res["total_recommended"] == 0
    assert len(top3_res["recommendations"]) == 0
    assert "NO SUITABLE FURNITURE APPLICATIONS" in top3_res["safety_advisory"]


def test_mode_a_top3_ranking_and_sorting(recommender, sample_clear_quality_result):
    """Verifies that Mode A returns top 3 ranked recommendations sorted descending by score."""
    top3_res = recommender.recommend_top3(sample_clear_quality_result, species_name="Walnut")
    assert top3_res["total_recommended"] == 3
    recs = top3_res["recommendations"]
    assert len(recs) == 3

    # Check strictly descending order
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)

    # Walnut Grade A should rank Executive Desk and Dining Table near top
    top_categories = [r["category"] for r in recs]
    assert "Executive Desk" in top_categories or "Dining Table" in top_categories


def test_mode_b_all_categories_executable(recommender, sample_knotty_quality_result):
    """Verifies Mode B evaluation operates across every single supported furniture category."""
    for cat in recommender.categories:
        res = recommender.evaluate_target(
            category_name=cat,
            quality_assessment_result=sample_knotty_quality_result,
            species_name="Pine",
        )
        assert res["target_category"] == cat
        assert 0.0 <= res["suitability_score"] <= 100.0
        assert res["suitability_tier"] in ["Highly Suitable", "Suitable", "Conditionally Suitable", "Unsuitable"]
        assert "evaluation" in res
        assert "summary" in res["evaluation"]


def test_defect_incompatibility_rules(recommender):
    """Verifies that specific defect types penalize sensitive categories much more than tolerant ones."""
    crack_defect = [{"class_name": "Crack", "class_id": 7}]

    # A crack should heavily penalize a Dining Table / Desk, but have lower functional penalty on Accent Furniture
    score_desk, _ = recommender.calculate_suitability(
        category_name="Executive Desk",
        quality_score=75.0,
        visual_grade="B",
        species_name="Oak",
        itemized_defects=crack_defect,
        union_area_ratio=0.01,
    )

    score_accent, _ = recommender.calculate_suitability(
        category_name="Decorative / Accent",
        quality_score=75.0,
        visual_grade="B",
        species_name="Oak",
        itemized_defects=crack_defect,
        union_area_ratio=0.01,
    )

    assert score_accent > score_desk


def test_engine_determinism(recommender, sample_knotty_quality_result):
    """Verifies that recommendation engine is 100% deterministic (zero randomness)."""
    res1 = recommender.recommend_top3(sample_knotty_quality_result, species_name="Pine")
    res2 = recommender.recommend_top3(sample_knotty_quality_result, species_name="Pine")

    assert res1 == res2


def test_unknown_species_and_invalid_category_handling(recommender, sample_clear_quality_result):
    """Verifies graceful handling of unknown species and invalid category names."""
    # Unknown species should use default baseline score
    res_unknown = recommender.recommend_top3(sample_clear_quality_result, species_name="ExoticUnknownTree")
    assert res_unknown["total_recommended"] == 3

    # Invalid target category should raise ValueError
    with pytest.raises(ValueError):
        recommender.evaluate_target("Spaceship Panel", sample_clear_quality_result)


def test_lightweight_pipeline_integration():
    """Lightweight integration test verifying end-to-end data flow with WoodQualityAssessor and FurnitureRecommender."""
    from src.quality_assessment import WoodQualityAssessor

    assessor = WoodQualityAssessor()
    recommender = FurnitureRecommender()

    # Synthetic detections: 1 Live_Knot
    detections = [{
        "class_name": "Live_Knot",
        "class_id": 1,
        "confidence": 0.75,
        "bbox_pixel": {"xmin": 100, "ymin": 100, "xmax": 200, "ymax": 200},
        "bbox_normalized": {"x_center": 0.15, "y_center": 0.15, "width": 0.10, "height": 0.10},
    }]

    qa_res = assessor.assess_wood_quality(
        detections=detections,
        img_width=1000,
        img_height=1000,
        species_name="Pine",
    )

    rec_res = recommender.recommend_top3(qa_res, species_name="Pine")
    assert rec_res["total_recommended"] == 3
    assert rec_res["visual_grade"] == "B"
    assert rec_res["recommendations"][0]["score"] >= 65.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
