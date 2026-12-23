"""Prevent species-model training until every target class has verified labels."""

import json
import os
from typing import List


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERIFICATION_PATH = os.path.join(
    PROJECT_ROOT, "data", "wood_species", "metadata", "label_verification.json"
)
PROJECT_CLASSES = {"oak", "pine", "walnut", "sheesham", "mahogany"}


def require_verified_species_labels() -> None:
    """Raise a clear error unless an explicit five-class review has been recorded."""
    if not os.path.isfile(VERIFICATION_PATH):
        raise RuntimeError(
            "Training is blocked: labels have not been verified. "
            f"Create '{VERIFICATION_PATH}' after a human reviews Walnut, Mahogany, "
            "Oak, Pine, and Sheesham labels."
        )

    with open(VERIFICATION_PATH, "r", encoding="utf-8") as verification_file:
        verification = json.load(verification_file)

    verified_classes = set(verification.get("verified_classes", []))
    if verification.get("status") != "verified" or verified_classes != PROJECT_CLASSES:
        raise RuntimeError(
            "Training is blocked: label verification must have status 'verified' and "
            "cover exactly oak, pine, walnut, sheesham, and mahogany."
        )
