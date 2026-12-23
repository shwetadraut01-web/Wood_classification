"""Train a separate provisional SVM from approved wood-surface images."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("oak", "pine", "walnut", "sheesham", "mahogany")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif"}


def extract_features_from_image(image: Image.Image) -> np.ndarray:
    """Extract compact colour and texture features from one surface image."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize((256, 256))
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
    quantized = grayscale // 16
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    glcm_values = []
    for property_name in ("contrast", "correlation", "energy", "homogeneity"):
        values = graycoprops(glcm, property_name)
        glcm_values.extend((values.mean(), values.std()))

    lbp = local_binary_pattern(grayscale, P=8, R=1, method="uniform")
    lbp_histogram, _ = np.histogram(lbp, bins=np.arange(12), range=(0, 11), density=True)
    colour_values = np.concatenate((rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))))
    return np.concatenate((colour_values, np.asarray(glcm_values), lbp_histogram))


def extract_features(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        return extract_features_from_image(image)


def load_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features, labels, filenames = [], [], []
    for species in CLASSES:
        for image_path in sorted((dataset_root / species).iterdir()):
            if image_path.name.startswith("._") or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            features.append(extract_features(image_path))
            labels.append(species)
            filenames.append(str(image_path.relative_to(dataset_root)))
    return np.asarray(features), np.asarray(labels), filenames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "phone_photos" / "approved",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "provisional_surface_svm.joblib",
    )
    args = parser.parse_args()

    features, labels, filenames = load_dataset(args.dataset)
    counts = Counter(labels)
    missing = [species for species in CLASSES if counts[species] < 8]
    if missing:
        raise ValueError(f"Each class needs at least 8 images; insufficient: {missing}")

    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.25, random_state=42, stratify=labels
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
    ])
    model.fit(features[train_indices], labels[train_indices])
    predictions = model.predict(features[test_indices])
    test_accuracy = accuracy_score(labels[test_indices], predictions)
    test_macro_f1 = f1_score(labels[test_indices], predictions, average="macro", zero_division=0)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    metadata_path = args.model.with_suffix(".json")
    metadata_path.write_text(json.dumps({
        "model_type": "provisional surface-image SVM",
        "classes": CLASSES,
        "dataset": str(args.dataset),
        "class_counts": dict(counts),
        "feature_count": int(features.shape[1]),
        "train_image_count": int(len(train_indices)),
        "test_image_count": int(len(test_indices)),
        "test_accuracy": round(float(test_accuracy), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "test_files": [filenames[index] for index in test_indices],
        "notice": "This model is isolated from the app and existing SVM. Its labels and image domain are user-provided and require real phone-photo validation before production use.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model: {args.model}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Held-out test accuracy: {test_accuracy:.2%}; macro F1: {test_macro_f1:.2%}")


if __name__ == "__main__":
    main()
