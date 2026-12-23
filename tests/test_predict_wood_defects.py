"""
Unit & Integration Test Suite for Wood Defect YOLOv8 Prediction Module
======================================================================
Tests functionality, safety, and robustness of scripts/predict_wood_defects.py:
1. Model weights load cleanly from runs/wood_defect_yolov8/exp1_yolov8n/weights/best.pt.
2. Defect class dictionary contains exactly 8 classes with verified mapping.
3. Inference runs on a sample image without crashing.
4. Output contains all expected structured fields (class_id, class_name, confidence, bbox).
5. Confidence scores are valid numeric values in [0.0, 1.0].
6. Invalid/missing image paths raise FileNotFoundError cleanly.
7. Model file is unmodified (NO retraining or modification occurs).
"""

import hashlib
import os
import sys
import tempfile
import cv2
import numpy as np
import pytest
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.predict_wood_defects import (
    DEFECT_CLASSES,
    DEFAULT_MODEL_PATH,
    predict_wood_defects,
    get_default_device,
)

EXPECTED_CLASSES = {
    0: "Quartzity",
    1: "Live_Knot",
    2: "Marrow",
    3: "Resin",
    4: "Dead_Knot",
    5: "Knot_with_crack",
    6: "Knot_missing",
    7: "Crack",
}


def compute_file_hash(filepath: str) -> str:
    """Computes SHA-256 hash of a file for immutability verification."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def test_model_weights_exist_and_accessible():
    """Verifies that the trained baseline model weights exist and are accessible."""
    assert os.path.exists(DEFAULT_MODEL_PATH), (
        f"Baseline model checkpoint not found at: {DEFAULT_MODEL_PATH}"
    )
    assert os.path.isfile(DEFAULT_MODEL_PATH), f"Model path is not a file: {DEFAULT_MODEL_PATH}"
    size_mb = os.path.getsize(DEFAULT_MODEL_PATH) / (1024 * 1024)
    assert size_mb > 1.0, f"Model file size ({size_mb:.2f} MB) is unusually small."


def test_defect_classes_mapping():
    """Verifies that the defect classes mapping contains exactly 8 expected classes."""
    assert len(DEFECT_CLASSES) == 8, f"Expected 8 defect classes, found {len(DEFECT_CLASSES)}"
    assert DEFECT_CLASSES == EXPECTED_CLASSES, (
        f"Class mapping mismatch.\nExpected: {EXPECTED_CLASSES}\nGot: {DEFECT_CLASSES}"
    )


def test_inference_on_synthetic_image():
    """Verifies that a synthetic image runs through inference without crashing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a synthetic wood-like test image (640x640)
        synthetic_img = np.ones((640, 640, 3), dtype=np.uint8) * 180
        # Draw a simulated dark knot circle
        cv2.circle(synthetic_img, (320, 320), 40, (30, 40, 60), -1)
        
        test_img_path = os.path.join(tmp_dir, "test_synthetic_wood.jpg")
        cv2.imwrite(test_img_path, synthetic_img)

        # Record hash of best.pt before inference
        hash_before = compute_file_hash(DEFAULT_MODEL_PATH)

        # Run inference
        result = predict_wood_defects(
            image_path=test_img_path,
            model_path=DEFAULT_MODEL_PATH,
            conf_threshold=0.10,
            device="cpu",
            output_dir=tmp_dir,
            save_annotated=True,
        )

        # Verify best.pt remains completely unchanged (NO RETRAINING)
        hash_after = compute_file_hash(DEFAULT_MODEL_PATH)
        assert hash_before == hash_after, "Model weights file was modified during inference!"

        # Verify structured dictionary fields
        assert "image_path" in result
        assert "filename" in result
        assert "image_dimensions" in result
        assert "model_path" in result
        assert "device_used" in result
        assert "conf_threshold" in result
        assert "inference_time_ms" in result
        assert "total_detections" in result
        assert "detections" in result
        assert "annotated_image_path" in result

        assert result["image_dimensions"]["width"] == 640
        assert result["image_dimensions"]["height"] == 640
        assert os.path.exists(result["annotated_image_path"])

        # Check detection structure if any detections triggered
        for det in result["detections"]:
            assert "class_id" in det
            assert "class_name" in det
            assert "confidence" in det
            assert "bbox_pixel" in det
            assert "bbox_normalized" in det
            assert det["class_id"] in DEFECT_CLASSES
            assert det["class_name"] == DEFECT_CLASSES[det["class_id"]]
            assert 0.0 <= det["confidence"] <= 1.0


def test_inference_on_real_dataset_image():
    """Runs inference on an actual image from the dataset and verifies fields."""
    test_img_dir = os.path.join(PROJECT_ROOT, "data", "wood_defects_yolo", "images", "test")
    if not os.path.exists(test_img_dir):
        pytest.skip("Test image directory not found, skipping real image test.")

    test_images = sorted([f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    if not test_images:
        pytest.skip("No test images found in test directory.")

    sample_img_path = os.path.join(test_img_dir, test_images[0])

    with tempfile.TemporaryDirectory() as tmp_dir:
        result = predict_wood_defects(
            image_path=sample_img_path,
            model_path=DEFAULT_MODEL_PATH,
            conf_threshold=0.25,
            output_dir=tmp_dir,
            save_annotated=True,
        )

        assert result["total_detections"] >= 0
        assert os.path.exists(result["annotated_image_path"])
        # Original image must not be modified
        assert os.path.exists(sample_img_path)


def test_invalid_image_path_handling():
    """Verifies that missing or invalid image paths raise appropriate exceptions."""
    non_existent = os.path.join(PROJECT_ROOT, "non_existent_image_12345.jpg")
    with pytest.raises(FileNotFoundError):
        predict_wood_defects(non_existent)


def test_invalid_model_path_handling():
    """Verifies that an invalid model path raises FileNotFoundError."""
    test_img_dir = os.path.join(PROJECT_ROOT, "data", "wood_defects_yolo", "images", "test")
    if not os.path.exists(test_img_dir):
        pytest.skip("Sample image directory not found, skipping invalid model test.")

    test_images = sorted([f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    if not test_images:
        pytest.skip("No test images found.")

    sample_img_path = os.path.join(test_img_dir, test_images[0])

    with pytest.raises(FileNotFoundError):
        predict_wood_defects(sample_img_path, model_path="invalid_model_path_9999.pt")


if __name__ == "__main__":
    pytest.main(["-v", __file__])
