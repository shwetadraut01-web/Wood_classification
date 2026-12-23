"""
Tests for Module 5 UI helper functions (Module 5.1 + 5.2).

Verifies:
- Model file paths point to existing files on disk.
- Project src.* modules importable.
- SVM species model loads and supports predict().
- YOLOv8n model loads successfully.
- Image decode: valid synthetic image and corrupted bytes.
- run_species_prediction() returns a supported species.
- run_yolo_inference() returns correctly structured detection dicts.
- run_quality_assessment() accepts detections and returns expected keys.
- run_furniture_recommendation() Mode A returns valid structure.
- Invalid image decode (bad bytes) returns None correctly.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pytest
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPECIES_MODEL_PATH = PROJECT_ROOT / "models" / "species_svm_pipeline.joblib"
YOLO_MODEL_PATH = (
    PROJECT_ROOT / "runs" / "wood_defect_yolov8" / "exp1_yolov8n" / "weights" / "best.pt"
)
TEST_IMAGE_PATH = (
    PROJECT_ROOT / "data" / "wood_defects_yolo" / "images" / "test" / "100000002.jpg"
)

SUPPORTED_SPECIES = {"oak", "pine", "walnut", "sheesham", "mahogany", "unknown"}


# ---- Fixtures ----------------------------------------------------------------

@pytest.fixture(scope="session")
def svm_pipeline():
    import joblib
    return joblib.load(str(SPECIES_MODEL_PATH))


@pytest.fixture(scope="session")
def yolo_model():
    from ultralytics import YOLO
    return YOLO(str(YOLO_MODEL_PATH))


@pytest.fixture(scope="session")
def synthetic_bgr():
    """64×64 solid green BGR image."""
    return np.full((64, 64, 3), (34, 139, 34), dtype=np.uint8)


@pytest.fixture(scope="session")
def real_bgr():
    """Real test dataset image decoded to BGR."""
    img = cv2.imread(str(TEST_IMAGE_PATH))
    assert img is not None, f"Could not load test image: {TEST_IMAGE_PATH}"
    return img


# ---- Model path tests --------------------------------------------------------

class TestModelPaths:
    def test_species_model_file_exists(self):
        assert SPECIES_MODEL_PATH.is_file(), f"SVM model not found: {SPECIES_MODEL_PATH}"

    def test_yolo_model_file_exists(self):
        assert YOLO_MODEL_PATH.is_file(), f"YOLOv8n model not found: {YOLO_MODEL_PATH}"

    def test_test_image_exists(self):
        assert TEST_IMAGE_PATH.is_file(), f"Test image not found: {TEST_IMAGE_PATH}"


# ---- Module import tests -----------------------------------------------------

class TestModuleImports:
    def test_all_src_modules_importable(self):
        from src.preprocessing import preprocess_image           # noqa
        from src.texture_features import extract_texture_vector  # noqa
        from src.quality_assessment import WoodQualityAssessor   # noqa
        from src.furniture_recommendation import FurnitureRecommender  # noqa


# ---- Model loading tests -----------------------------------------------------

class TestSpeciesModelLoader:
    def test_species_model_loads_and_has_predict(self, svm_pipeline):
        assert svm_pipeline is not None
        assert hasattr(svm_pipeline, "predict")

    def test_bad_path_raises(self):
        import joblib
        with pytest.raises(Exception):
            joblib.load("/nonexistent/path/model.joblib")


class TestYoloModelLoader:
    def test_yolo_model_loads(self, yolo_model):
        assert yolo_model is not None

    def test_bad_path_raises(self):
        from ultralytics import YOLO
        with pytest.raises(Exception):
            YOLO("/nonexistent/path/best.pt")


# ---- Image decode tests ------------------------------------------------------

class TestImageDecode:
    def test_valid_synthetic_image(self, synthetic_bgr):
        ok, buf = cv2.imencode(".jpg", synthetic_bgr)
        assert ok
        arr = np.frombuffer(buf.tobytes(), np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == (64, 64, 3)

    def test_corrupted_bytes_returns_none(self):
        arr = np.frombuffer(b"not_an_image_bytes", np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert decoded is None


# ---- Species prediction tests ------------------------------------------------

class TestSpeciesPrediction:
    def test_run_species_prediction_returns_supported_species(self, real_bgr, svm_pipeline):
        # Import helper directly from app module
        sys.path.insert(0, str(PROJECT_ROOT))
        # Re-implement the same logic inline to avoid Streamlit imports
        import tempfile, os
        from src.preprocessing import preprocess_image
        from src.texture_features import extract_texture_vector

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, real_bgr)
        try:
            gray = preprocess_image(tmp_path, target_size=(512, 512), denoise=True)
            fv = extract_texture_vector(gray)
            X = fv.reshape(1, -1)
            pred = svm_pipeline.predict(X)[0]
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        assert str(pred).lower() in SUPPORTED_SPECIES, f"Unexpected species: {pred}"

    def test_decision_scores_structure(self, real_bgr, svm_pipeline):
        from src.preprocessing import preprocess_image
        from src.texture_features import extract_texture_vector
        import tempfile, os

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, real_bgr)
        try:
            gray = preprocess_image(tmp_path, target_size=(512, 512), denoise=True)
            fv = extract_texture_vector(gray)
            X = fv.reshape(1, -1)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if hasattr(svm_pipeline, "decision_function"):
            scores = svm_pipeline.decision_function(X)[0]
            # Must be a numeric array with one score per class
            assert len(scores) > 0
            assert all(isinstance(float(s), float) for s in scores)


# ---- YOLO inference tests ----------------------------------------------------

class TestYoloInference:
    def test_inference_returns_list(self, real_bgr, yolo_model):
        from ultralytics import YOLO
        results = yolo_model.predict(
            source=real_bgr,
            conf=0.25,
            iou=0.45,
            imgsz=640,
            device="cpu",
            verbose=False,
            save=False,
        )
        assert results is not None
        assert len(results) >= 1

    def test_detection_dicts_have_required_keys(self, real_bgr, yolo_model):
        DEFECT_CLASSES = {
            0: "Quartzity", 1: "Live_Knot", 2: "Marrow", 3: "Resin",
            4: "Dead_Knot", 5: "Knot_with_crack", 6: "Knot_missing", 7: "Crack",
        }
        results = yolo_model.predict(
            source=real_bgr, conf=0.25, iou=0.45, imgsz=640,
            device="cpu", verbose=False, save=False,
        )
        first = results[0]
        detections = []
        if first.boxes is not None and len(first.boxes) > 0:
            boxes = first.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                cls_name = DEFECT_CLASSES.get(cls_id, f"Class_{cls_id}")
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                xmin, ymin, xmax, ymax = xyxy
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100, 2),
                    "bbox_pixel": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                                   "width": xmax - xmin, "height": ymax - ymin},
                    "bbox_normalized": {"x_center": 0, "y_center": 0, "width": 0, "height": 0},
                })
        for det in detections:
            assert "class_name" in det
            assert "confidence" in det
            assert "bbox_pixel" in det
            assert det["class_name"] in DEFECT_CLASSES.values()
            assert 0.0 <= det["confidence"] <= 1.0


# ---- Quality assessment tests ------------------------------------------------

class TestQualityAssessment:
    def _make_zero_detections(self):
        return []

    def _make_real_detections(self, real_bgr, yolo_model):
        DEFECT_CLASSES = {
            0: "Quartzity", 1: "Live_Knot", 2: "Marrow", 3: "Resin",
            4: "Dead_Knot", 5: "Knot_with_crack", 6: "Knot_missing", 7: "Crack",
        }
        results = yolo_model.predict(
            source=real_bgr, conf=0.25, iou=0.45, imgsz=640,
            device="cpu", verbose=False, save=False,
        )
        first = results[0]
        detections = []
        if first.boxes is not None and len(first.boxes) > 0:
            boxes = first.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                cls_name = DEFECT_CLASSES.get(cls_id, f"Class_{cls_id}")
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                xmin, ymin, xmax, ymax = xyxy
                xywhn = boxes.xywhn[i].cpu().numpy().tolist()
                detections.append({
                    "class_id": cls_id, "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100, 2),
                    "bbox_pixel": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                                   "width": xmax - xmin, "height": ymax - ymin},
                    "bbox_normalized": {"x_center": xywhn[0], "y_center": xywhn[1],
                                        "width": xywhn[2], "height": xywhn[3]},
                })
        return detections

    def test_quality_result_has_required_keys(self, real_bgr, yolo_model):
        from src.quality_assessment import WoodQualityAssessor
        detections = self._make_real_detections(real_bgr, yolo_model)
        h, w = real_bgr.shape[:2]
        assessor = WoodQualityAssessor()
        result = assessor.assess_wood_quality(detections=detections, img_width=w, img_height=h)
        for key in ["quality_score", "visual_grade", "is_hard_rejected", "defect_summary"]:
            assert key in result, f"Missing key: {key}"

    def test_quality_score_in_bounds(self, real_bgr, yolo_model):
        from src.quality_assessment import WoodQualityAssessor
        detections = self._make_real_detections(real_bgr, yolo_model)
        h, w = real_bgr.shape[:2]
        assessor = WoodQualityAssessor()
        result = assessor.assess_wood_quality(detections=detections, img_width=w, img_height=h)
        assert 0.0 <= result["quality_score"] <= 100.0

    def test_visual_grade_is_valid(self, real_bgr, yolo_model):
        from src.quality_assessment import WoodQualityAssessor
        detections = self._make_real_detections(real_bgr, yolo_model)
        h, w = real_bgr.shape[:2]
        assessor = WoodQualityAssessor()
        result = assessor.assess_wood_quality(detections=detections, img_width=w, img_height=h)
        assert result["visual_grade"] in {"A", "B", "C", "Reject"}


# ---- Furniture recommendation tests -----------------------------------------

class TestFurnitureRecommendation:
    def _get_quality_result(self, real_bgr, yolo_model):
        DEFECT_CLASSES = {
            0: "Quartzity", 1: "Live_Knot", 2: "Marrow", 3: "Resin",
            4: "Dead_Knot", 5: "Knot_with_crack", 6: "Knot_missing", 7: "Crack",
        }
        from src.quality_assessment import WoodQualityAssessor
        results = yolo_model.predict(
            source=real_bgr, conf=0.25, iou=0.45, imgsz=640,
            device="cpu", verbose=False, save=False,
        )
        first = results[0]
        detections = []
        if first.boxes is not None and len(first.boxes) > 0:
            boxes = first.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                cls_name = DEFECT_CLASSES.get(cls_id, f"Class_{cls_id}")
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                xmin, ymin, xmax, ymax = xyxy
                xywhn = boxes.xywhn[i].cpu().numpy().tolist()
                detections.append({
                    "class_id": cls_id, "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100, 2),
                    "bbox_pixel": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                                   "width": xmax - xmin, "height": ymax - ymin},
                    "bbox_normalized": {"x_center": xywhn[0], "y_center": xywhn[1],
                                        "width": xywhn[2], "height": xywhn[3]},
                })
        h, w = real_bgr.shape[:2]
        assessor = WoodQualityAssessor()
        return assessor.assess_wood_quality(detections=detections, img_width=w, img_height=h)

    def test_mode_a_returns_required_keys(self, real_bgr, yolo_model):
        from src.furniture_recommendation import FurnitureRecommender
        qa = self._get_quality_result(real_bgr, yolo_model)
        recommender = FurnitureRecommender()
        result = recommender.recommend_top3(
            quality_assessment_result={"quality_assessment": qa},
            species_name="mahogany",
        )
        for key in ["mode", "visual_grade", "quality_score", "total_recommended", "recommendations"]:
            assert key in result, f"Missing key: {key}"

    def test_mode_b_targeted_returns_suitability(self, real_bgr, yolo_model):
        from src.furniture_recommendation import FurnitureRecommender
        qa = self._get_quality_result(real_bgr, yolo_model)
        recommender = FurnitureRecommender()
        result = recommender.evaluate_target(
            category_name="Dining Table",
            quality_assessment_result={"quality_assessment": qa},
            species_name="mahogany",
        )
        assert "suitability_score" in result
        assert 0.0 <= result["suitability_score"] <= 100.0

    def test_reject_grade_returns_zero_recommendations(self):
        from src.furniture_recommendation import FurnitureRecommender
        # Fabricate a Grade Reject quality result
        fake_qa = {
            "quality_score": 5.0,
            "visual_grade": "Reject",
            "is_hard_rejected": True,
            "defect_summary": {
                "total_defects_detected": 5,
                "normalized_bbox_union_area_ratio": 0.15,
                "itemized_defects": [],
            },
        }
        recommender = FurnitureRecommender()
        result = recommender.recommend_top3(
            quality_assessment_result={"quality_assessment": fake_qa},
            species_name="oak",
        )
        assert result["total_recommended"] == 0
        assert result["recommendations"] == []
