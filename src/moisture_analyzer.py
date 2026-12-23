"""
src/moisture_analyzer.py
Visual wood surface moisture condition heuristics and diagnostic analysis.

Provides honest, transparent optical analysis of wood surfaces to detect
visual cues associated with dampness, water marks, or dry timber.
Clearly distinguished from physical moisture meter measurements and trained neural networks.
"""

import cv2
import numpy as np


def analyze_surface_moisture(img_bgr: np.ndarray) -> dict:
    """
    Analyzes visual surface characteristics of a wood image to estimate
    moisture condition (Apparently Dry, Visible Dampness, Water Staining, or Uncertain).

    Returns:
        dict containing:
            - visual_condition: str
            - estimated_range: str
            - model_status: str (identifying experimental heuristic, NOT a trained model)
            - condition_confidence: None (no fake confidence percentage)
            - characteristics: list[str]
            - recommendation: str
            - metrics: dict of measured optical values
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "visual_condition": "Uncertain",
            "estimated_range": "Indeterminate",
            "model_status": "Experimental Computer Vision Heuristic (No AI Model Trained)",
            "condition_confidence": None,
            "characteristics": ["Invalid or empty image data."],
            "recommendation": "Provide a valid wood surface photograph.",
            "metrics": {},
        }

    h, w = img_bgr.shape[:2]
    total_pixels = h * w

    # 1. Color space transformations
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    l_channel = lab[:, :, 0]
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    l_mean = float(np.mean(l_channel))
    l_std = float(np.std(l_channel))
    s_mean = float(np.mean(s_channel))
    v_mean = float(np.mean(v_channel))

    # 2. Extreme exposure checks -> Uncertain
    if l_mean < 35.0:
        return {
            "visual_condition": "Uncertain",
            "estimated_range": "Indeterminate",
            "model_status": "Experimental Computer Vision Heuristic (No AI Model Trained)",
            "condition_confidence": None,
            "characteristics": [
                f"Image is severely underexposed (Mean Luminance: {l_mean:.1f}/255).",
                "Insufficient illumination to distinguish surface wetness from dark shadows.",
            ],
            "recommendation": "Retake photo with uniform, diffuse natural lighting across the wood grain.",
            "metrics": {"luminance_mean": l_mean, "luminance_std": l_std},
        }

    if l_mean > 235.0:
        return {
            "visual_condition": "Uncertain",
            "estimated_range": "Indeterminate",
            "model_status": "Experimental Computer Vision Heuristic (No AI Model Trained)",
            "condition_confidence": None,
            "characteristics": [
                f"Image is overexposed / washed out (Mean Luminance: {l_mean:.1f}/255).",
                "Highlight clipping prevents accurate surface reflectance evaluation.",
            ],
            "recommendation": "Reduce exposure or avoid direct flash reflection directly over the plank.",
            "metrics": {"luminance_mean": l_mean, "luminance_std": l_std},
        }

    # 3. Specular reflection (free liquid surface sheen)
    # Free water creates high-intensity specular reflection glints
    specular_mask = (v_channel > 240) & (s_channel < 35)
    specular_pixels = int(np.sum(specular_mask))
    specular_pct = (specular_pixels / total_pixels) * 100.0

    # 4. Localized dark pooling (damp soaking)
    # Water-saturated wood absorbs light more efficiently, causing localized darker regions
    dark_thresh = max(20.0, l_mean - 1.35 * l_std)
    dark_mask = (l_channel < dark_thresh) & (l_channel > 10)
    dark_pixels = int(np.sum(dark_mask))
    dark_patch_pct = (dark_pixels / total_pixels) * 100.0

    # Saturation within the dark regions: wet timber has rich chromatic saturation
    if dark_pixels > 50:
        dark_s_mean = float(np.mean(s_channel[dark_mask]))
    else:
        dark_s_mean = 0.0

    # 5. Tide-mark / water staining ring edge detection
    # Water stains leave distinctive mineral/tannin perimeter borders
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 40, 110)
    # Filter edges co-located with dark patch boundaries
    edge_near_dark = cv2.bitwise_and(edges, edges, mask=dark_mask.astype(np.uint8) * 255)
    stain_edge_pct = (int(np.sum(edge_near_dark > 0)) / total_pixels) * 100.0

    # 6. Classification heuristics
    characteristics = []
    metrics = {
        "luminance_mean": round(l_mean, 1),
        "luminance_std": round(l_std, 1),
        "saturation_mean": round(s_mean, 1),
        "specular_glint_percent": round(specular_pct, 2),
        "dark_patch_percent": round(dark_patch_pct, 1),
        "dark_region_saturation": round(dark_s_mean, 1),
        "stain_boundary_index": round(stain_edge_pct, 2),
    }

    # Rule evaluation
    # A. Visible Dampness: Specular gloss highlights + dark pooling with high saturation
    if (specular_pct >= 0.25 and dark_patch_pct >= 5.0) or (dark_patch_pct >= 12.0 and dark_s_mean >= s_mean * 1.15):
        condition = "Visible Dampness"
        estimated_range = "18% – 25%+ (Visual Dampness Estimate)"
        characteristics.append(f"Surface exhibits specular reflection highlights ({specular_pct:.2f}% of pixels).")
        characteristics.append(f"Localized dark pooling detected across {dark_patch_pct:.1f}% of surface area.")
        characteristics.append(f"Color saturation is elevated in dark patches (Saturation: {dark_s_mean:.1f}), consistent with moisture absorption.")
        recommendation = (
            "Active or recent moisture suspected on the timber surface. Do not machine, plane, glue, or seal. "
            "Use a calibrated pin-type or pinless wood moisture meter across multiple zones to measure true core moisture."
        )

    # B. Water Staining: Prominent perimeter tide-marks / irregular stain halos without wet sheen
    elif (stain_edge_pct >= 0.65 and dark_patch_pct >= 4.0) or (dark_patch_pct >= 15.0 and specular_pct < 0.15):
        condition = "Water Staining"
        estimated_range = "14% – 20% (Staining / Historic Moisture Estimate)"
        characteristics.append(f"High-contrast perimeter discoloration and tide-marks detected (Boundary Index: {stain_edge_pct:.2f}%).")
        characteristics.append(f"Irregular darkened patches comprise {dark_patch_pct:.1f}% of the visible surface.")
        characteristics.append("Low specular gloss indicates staining may be dry or historic water damage rather than standing surface water.")
        recommendation = (
            "Discoloration consistent with water marking or mineral stain deposition. Verify with a handheld moisture meter "
            "to confirm whether dampness is active before sanding or applying translucent wood finish."
        )

    # C. Apparently Dry: Uniform diffuse matte reflectance, low dark pooling, low specular gloss
    elif dark_patch_pct < 8.0 and specular_pct < 0.20 and l_std < 42.0:
        condition = "Apparently Dry"
        estimated_range = "8% – 12% (Typical Dry Equilibrium Estimate)"
        characteristics.append(f"Uniform diffuse surface luminance (Luminance Std: {l_std:.1f}).")
        characteristics.append("Matte reflectance profile with no standing moisture or specular gloss glints.")
        characteristics.append(f"Minimal dark pooling detected ({dark_patch_pct:.1f}% within natural grain variation).")
        recommendation = (
            "Surface shows visual characteristics of seasoned, dry wood. For fine furniture or indoor joinery, "
            "verify with a calibrated moisture meter that wood is within the target 8%–12% equilibrium moisture content (EMC)."
        )

    # D. Uncertain: Conflicting cues or ambiguous grain contrast
    else:
        condition = "Uncertain"
        estimated_range = "Indeterminate"
        characteristics.append(f"Surface exhibits high grain contrast or uneven shading (Luminance Std: {l_std:.1f}).")
        characteristics.append(f"Dark regions ({dark_patch_pct:.1f}%) and specular glints ({specular_pct:.2f}%) yield ambiguous moisture indicators.")
        characteristics.append("Optical heuristics cannot reliably differentiate natural dark grain pigmentation from moisture effects.")
        recommendation = (
            "Optical cues are inconclusive. Wood species grain pigmentation or shadows interfere with visual classification. "
            "A physical handheld wood moisture meter measurement is required."
        )

    return {
        "visual_condition": condition,
        "estimated_range": estimated_range,
        "model_status": "Experimental Computer Vision Heuristic (No AI Model Trained)",
        "condition_confidence": None,  # No fake confidence number!
        "characteristics": characteristics,
        "recommendation": recommendation,
        "metrics": metrics,
    }
