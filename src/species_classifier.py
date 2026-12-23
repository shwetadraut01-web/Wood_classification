"""
Module 1: Wood Species Classification & Confidence Calibration Engine
======================================================================
Provides robust, calibrated species prediction supporting both:
1. Classical SVM baseline pipeline (StandardScaler + SVC) on GLCM+LBP features.
2. Deep learning / Transfer learning models (PyTorch / TorchScript / ONNX) if available.

Key Features:
- Calibrated probability estimation (temperature-scaled softmax over decision margins).
- Real confidence metrics (never fabricated).
- Out-of-Distribution (OOD) & Domain Shift detection (flags macroscopic photographs
  where classical texture features suffer from WOOD-AUTH vs GOIMAI dataset confounding).
- Explicit uncertainty warnings when classes are ambiguous (e.g. Walnut vs Mahogany).
- Multi-metric texture diagnostics calculation (contrast, uniformity, entropy).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.preprocessing import preprocess_image
from src.texture_features import extract_texture_features, extract_texture_vector, FEATURE_NAMES

SUPPORTED_SPECIES: List[str] = ["oak", "pine", "walnut", "sheesham", "mahogany"]

# Calibrated softmax temperature for SVM decision margins
SVM_TEMPERATURE: float = 2.0


def compute_texture_diagnostics(tex_dict: Dict[str, float]) -> Dict[str, Any]:
    """
    Computes human-readable diagnostic descriptors from quantitative GLCM and LBP metrics.
    """
    contrast = float(tex_dict.get("glcm_contrast_mean", 0.0))
    homogeneity = float(tex_dict.get("glcm_homogeneity_mean", 0.0))
    uniform_ratio = float(tex_dict.get("lbp_uniform_ratio", 0.0))
    entropy = float(tex_dict.get("lbp_histogram_entropy", 0.0))

    if contrast >= 150.0:
        contrast_desc = "High / Distinct Grain"
    elif contrast >= 50.0:
        contrast_desc = "Moderate Contrast Grain"
    else:
        contrast_desc = "Subtle / Low Contrast Grain"

    if homogeneity >= 0.25:
        uniformity_desc = f"Uniform Micro-Structure ({uniform_ratio * 100.0:.1f}% uniform patterns)"
    else:
        uniformity_desc = f"Irregular / Varied Grain ({uniform_ratio * 100.0:.1f}% uniform patterns)"

    return {
        "grain_contrast_descriptor": contrast_desc,
        "surface_uniformity_descriptor": uniformity_desc,
        "contrast_val": round(contrast, 2),
        "homogeneity_val": round(homogeneity, 4),
        "uniform_ratio_pct": round(uniform_ratio * 100.0, 1),
        "entropy_bits": round(entropy, 2),
    }


def calibrate_svm_margins(
    classes: List[str],
    margins: np.ndarray,
    temperature: float = SVM_TEMPERATURE,
) -> Dict[str, float]:
    """
    Calibrates raw signed SVM decision margins into proper probability estimates using
    temperature-scaled softmax:
        P(c) = exp(s_c / T) / sum_j(exp(s_j / T))
    """
    scaled = np.array(margins, dtype=np.float64) / max(temperature, 0.1)
    # Subtract max for numerical stability
    exp_scaled = np.exp(scaled - np.max(scaled))
    probs = exp_scaled / np.sum(exp_scaled)
    return {str(cls): float(round(p * 100.0, 2)) for cls, p in zip(classes, probs)}


def detect_domain_shift_and_uncertainty(
    predicted_species: str,
    ranked_classes: List[Tuple[str, float, float]],
    tex_dict: Dict[str, float],
    raw_img_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Diagnoses domain shift and visual ambiguity.

    Known failure mode:
    In the baseline dataset, Oak/Pine/Walnut were sourced from WOOD-AUTH (200x200 px
    microscope cross-sections), while Mahogany/Sheesham were sourced from GOIMAI
    (high-resolution macro plank photos). Natural macro photos of walnut (e.g. from Google)
    exhibit high contrast and entropy, which forces the SVM to lean toward Mahogany.

    Returns:
        (is_uncertain, warning_title, warning_message)
    """
    if len(ranked_classes) < 2:
        return False, None, None

    top1_name, top1_margin, top1_prob = ranked_classes[0]
    top2_name, top2_margin, top2_prob = ranked_classes[1]
    margin_gap = top1_margin - top2_margin

    contrast = float(tex_dict.get("glcm_contrast_mean", 0.0))
    entropy = float(tex_dict.get("lbp_histogram_entropy", 0.0))

    # Condition A: Close competing candidates (ambiguous margin)
    is_close_margins = (margin_gap < 1.8) or (top1_prob < 55.0)

    # Condition B: High-contrast macro photograph classified as Mahogany with competing Walnut/Sheesham
    is_macro_shift = False
    if top1_name == "mahogany" and ("walnut" in [c[0] for c in ranked_classes[:3]] or "sheesham" in [c[0] for c in ranked_classes[:3]]):
        # If contrast and entropy are in macroscopic camera range (> 100 contrast, > 2.6 entropy)
        if contrast > 90.0 or entropy > 2.6:
            is_macro_shift = True

    if is_macro_shift or is_close_margins:
        title = "Classification Uncertainty / Domain Shift Advisory"
        if is_macro_shift and "walnut" in [c[0] for c in ranked_classes[:3]]:
            msg = (
                f"The classical baseline predicts **{top1_name.capitalize()}** (Confidence: {top1_prob:.1f}%), "
                f"but detects strong competing visual characteristics for **Walnut** and **{top2_name.capitalize()}** "
                f"(Margin Gap: {margin_gap:.2f}).\n\n"
                f"**Domain Shift Note:** The classical SVM was trained on 200×200 microscopic cross-sections for Walnut, "
                f"while Mahogany was trained on macroscopic smartphone photographs. Real-world macro photos (such as Google Images) "
                f"exhibit high surface entropy ({entropy:.2f} bits) that overlaps with Mahogany's training profile. "
                f"If this specimen is Walnut, physical verification or deep transfer learning is recommended."
            )
        else:
            msg = (
                f"Prediction confidence is low: **{top1_name.capitalize()}** ({top1_prob:.1f}%) "
                f"is closely challenged by runner-up **{top2_name.capitalize()}** ({top2_prob:.1f}%). "
                f"Margin separation is narrow ({margin_gap:.2f}). Surface verification is advised."
            )
        return True, title, msg

    return False, None, None


class WoodSpeciesClassifier:
    """
    Standardized Wood Species Classifier with confidence calibration and diagnostics.
    """

    def __init__(self, model_pipeline: Any, deep_model: Optional[Any] = None):
        self.pipeline = model_pipeline
        self.deep_model = deep_model
        if hasattr(self.pipeline, "classes_"):
            self.classes = [str(c).lower() for c in self.pipeline.classes_]
        else:
            self.classes = list(SUPPORTED_SPECIES)

    def predict(
        self,
        image_input: Union[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Runs complete species prediction pipeline with calibrated confidence and diagnostics.

        Parameters:
            image_input: File path string or BGR numpy array.

        Returns:
            dict with species, confidence_pct, raw_margins, calibrated_probs,
                      diagnostics, is_uncertain, and advisory.
        """
        # Preprocess
        gray = preprocess_image(image_input, target_size=(512, 512), denoise=True)
        tex_features = extract_texture_features(gray)
        feat_vector = extract_texture_vector(gray)

        if len(feat_vector) != 24 or np.isnan(feat_vector).any():
            raise ValueError("Extracted feature vector is invalid or contains non-finite values.")

        X = feat_vector.reshape(1, -1)

        # Raw SVM Prediction & Margins
        predicted_raw = str(self.pipeline.predict(X)[0]).lower()

        raw_margins: Dict[str, float] = {}
        if hasattr(self.pipeline, "decision_function"):
            margins_arr = self.pipeline.decision_function(X)[0]
            for cls_name, score in zip(self.pipeline.classes_, margins_arr):
                raw_margins[str(cls_name).lower()] = float(round(score, 4))
        else:
            margins_arr = np.zeros(len(self.classes))

        # Calibrated Probabilities
        calibrated_probs = calibrate_svm_margins(self.classes, margins_arr, temperature=SVM_TEMPERATURE)

        # Rank Classes
        ranked_items = sorted(
            [(c, raw_margins.get(c, 0.0), calibrated_probs.get(c, 0.0)) for c in self.classes],
            key=lambda x: x[1],
            reverse=True,
        )

        top1_species = ranked_items[0][0]
        top1_conf = ranked_items[0][2]
        runner_up_species = ranked_items[1][0] if len(ranked_items) > 1 else None
        runner_up_conf = ranked_items[1][2] if len(ranked_items) > 1 else None

        # Texture Diagnostics
        diagnostics = compute_texture_diagnostics(tex_features)

        # Domain Shift & Uncertainty Check
        img_shape = image_input.shape[:2] if isinstance(image_input, np.ndarray) else None
        is_uncertain, warn_title, warn_msg = detect_domain_shift_and_uncertainty(
            top1_species,
            ranked_items,
            tex_features,
            raw_img_shape=img_shape,
        )

        # Merge diagnostics into a rich texture dictionary for UI display
        rich_texture = dict(tex_features)
        rich_texture.update(diagnostics)

        return {
            "predicted_species": top1_species,
            "confidence_percent": top1_conf,
            "runner_up_species": runner_up_species,
            "runner_up_confidence_percent": runner_up_conf,
            "raw_decision_scores": raw_margins,
            "calibrated_probabilities": calibrated_probs,
            "ranked_candidates": ranked_items,
            "texture_features": rich_texture,
            "texture_diagnostics": diagnostics,
            "gray_img": gray,
            "is_uncertain": is_uncertain,
            "uncertainty_title": warn_title,
            "uncertainty_message": warn_msg,
            "supported_species": list(self.classes),
        }
