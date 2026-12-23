"""
Wood Defect Dataset Health & Inspection Script (Module 2)
=========================================================
Performs direct inspection and validation of the raw 4,000-image
"Large Scale Image Dataset of Wood Surface Defects" located in data/wood_defects_raw/.

Calculates all metrics directly from disk files:
1. Exact total image count
2. Exact total label file count
3. Exact total bounding box count
4. Actual class IDs present (0 through 7)
5. Exact class mapping to 8 benchmark defect categories
6. Number of images containing each class
7. Number of bounding boxes per class
8. Image-label matching integrity (missing labels, orphan labels)
9. Bounding box validity (coordinates in [0, 1], positive dimensions)
10. Image integrity and OpenCV decoding (corrupt image check)
11. Duplicate filenames check
12. Image dimensions (min, max, common, unique)
13. Split folder analysis (train/val/test presence)
14. data.yaml detection
"""

import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DEFECTS_DIR = os.path.join(DATA_DIR, "wood_defects_raw")

# Standard 8-Class Index Mapping from Kaggle / VSB Benchmark
CLASS_MAPPING = {
    0: "Quartzity",
    1: "Live_Knot",
    2: "Marrow",
    3: "Resin",
    4: "Dead_Knot",
    5: "Knot_with_crack",
    6: "Knot_missing",
    7: "Crack",
}


def find_raw_image_and_label_dirs(base_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Locates the images and labels folders within data/wood_defects_raw.
    """
    img_dir = None
    lbl_dir = None

    for root, dirs, files in os.walk(base_dir):
        # Check if directory has images
        if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
            if img_dir is None:
                img_dir = root
        # Check if directory has .txt YOLO label files
        if any(f.lower().endswith('.txt') and f.lower() not in ['classes.txt', '_classes.txt'] for f in files):
            if lbl_dir is None:
                lbl_dir = root

    return img_dir, lbl_dir


def inspect_wood_defects():
    print("=" * 82)
    print(" WOOD DEFECT DATASET COMPREHENSIVE AUDIT & INSPECTION ")
    print("=" * 82)
    print(f" Source Directory : {RAW_DEFECTS_DIR}")

    if not os.path.exists(RAW_DEFECTS_DIR):
        print(f" [ERROR] Directory not found: {RAW_DEFECTS_DIR}")
        return

    img_dir, lbl_dir = find_raw_image_and_label_dirs(RAW_DEFECTS_DIR)

    if not img_dir or not lbl_dir:
        print(" [ERROR] Could not locate both image and label directories.")
        return

    print(f" Images Directory : {img_dir}")
    print(f" Labels Directory : {lbl_dir}")

    # 1. Gather all files
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')) and not f.startswith('.')])
    lbl_files = sorted([f for f in os.listdir(lbl_dir) if f.lower().endswith('.txt') and not f.startswith('.')])

    total_images = len(img_files)
    total_labels = len(lbl_files)

    # 2. Check 1-to-1 Filename Matching
    img_basenames = {os.path.splitext(f)[0]: f for f in img_files}
    lbl_basenames = {os.path.splitext(f)[0]: f for f in lbl_files}

    missing_labels = [f for b, f in img_basenames.items() if b not in lbl_basenames]
    orphan_labels = [f for b, f in lbl_basenames.items() if b not in img_basenames]

    # 3. Check for Duplicate Filenames
    img_name_counts = Counter(img_files)
    duplicates = [name for name, count in img_name_counts.items() if count > 1]

    # 4. Check data.yaml / metadata files
    data_yaml_found = False
    data_yaml_path = None
    for root, dirs, files in os.walk(RAW_DEFECTS_DIR):
        for f in files:
            if f.lower() in ["data.yaml", "dataset.yaml"]:
                data_yaml_found = True
                data_yaml_path = os.path.join(root, f)

    # 5. Check for pre-existing train/val/test folders
    split_folders_found = False
    for item in os.listdir(RAW_DEFECTS_DIR):
        if item.lower() in ["train", "val", "validation", "test"]:
            split_folders_found = True

    # 6. Parse and Validate Bounding Boxes
    class_box_counts = Counter()
    class_image_sets = defaultdict(set)
    total_bounding_boxes = 0
    invalid_class_ids = []
    invalid_bounding_boxes = []

    for lbl_f in lbl_files:
        lbl_path = os.path.join(lbl_dir, lbl_f)
        basename = os.path.splitext(lbl_f)[0]

        with open(lbl_path, "r", encoding="utf-8") as fp:
            lines = [l.strip() for l in fp.readlines() if l.strip()]

        for line_idx, line in enumerate(lines):
            tokens = line.split()
            if len(tokens) < 5:
                invalid_bounding_boxes.append((lbl_f, line_idx, line, "Fewer than 5 elements"))
                continue

            try:
                cls_id = int(tokens[0])
                x_c = float(tokens[1])
                y_c = float(tokens[2])
                w = float(tokens[3])
                h = float(tokens[4])
            except ValueError:
                invalid_bounding_boxes.append((lbl_f, line_idx, line, "Non-numeric coordinates"))
                continue

            # Check class ID
            if cls_id not in CLASS_MAPPING:
                invalid_class_ids.append((lbl_f, line_idx, cls_id))

            # Check coordinates
            if not (0.0 <= x_c <= 1.0 and 0.0 <= y_c <= 1.0):
                invalid_bounding_boxes.append((lbl_f, line_idx, line, "Center out of [0, 1]"))
            if w <= 0.0 or h <= 0.0 or w > 1.0 or h > 1.0:
                invalid_bounding_boxes.append((lbl_f, line_idx, line, "Width/Height invalid"))

            total_bounding_boxes += 1
            class_box_counts[cls_id] += 1
            class_image_sets[cls_id].add(basename)

    # 7. Decode All 4,000 Images for Integrity & Dimensions
    print(f"\n Decoding all {total_images:,} images with OpenCV to check integrity & dimensions...")
    corrupted_images = []
    dimension_counts = Counter()

    for idx, img_f in enumerate(img_files):
        img_path = os.path.join(img_dir, img_f)
        try:
            img = cv2.imread(img_path)
            if img is None:
                corrupted_images.append(img_path)
            else:
                h, w, c = img.shape
                dimension_counts[(w, h, c)] += 1
        except Exception as e:
            corrupted_images.append(f"{img_path} ({e})")

        if (idx + 1) % 1000 == 0:
            print(f"  -> Verified {idx + 1:,} / {total_images:,} images...")

    dims_list = list(dimension_counts.keys())
    widths = [d[0] for d in dims_list]
    heights = [d[1] for d in dims_list]
    min_dim = f"{min(widths)} x {min(heights)}" if widths else "N/A"
    max_dim = f"{max(widths)} x {max(heights)}" if widths else "N/A"
    common_dim_tuple, common_dim_cnt = dimension_counts.most_common(1)[0]
    common_dim = f"{common_dim_tuple[0]} x {common_dim_tuple[1]} ({common_dim_cnt:,} images, {common_dim_tuple[2]} channels)"

    # Print Formatted Inspection Results
    print("\n" + "=" * 82)
    print(" INSPECTION & AUDIT RESULTS")
    print("=" * 82)

    print(f" Actual Total Images         : {total_images:,}")
    print(f" Actual Total Label Files    : {total_labels:,}")
    print(f" Actual Total Bounding Boxes : {total_bounding_boxes:,}")
    print(f" Corrupted / Unreadable Imgs : {len(corrupted_images)}")
    print(f" Missing Labels (Img w/o Lbl): {len(missing_labels)}")
    print(f" Labels Without Images       : {len(orphan_labels)}")
    print(f" Invalid Class IDs           : {len(invalid_class_ids)}")
    print(f" Invalid Bounding Boxes      : {len(invalid_bounding_boxes)}")
    print(f" Duplicate Filenames         : {len(duplicates)}")
    print(f" Image Dimensions (Min / Max): Min: {min_dim} | Max: {max_dim}")
    print(f" Most Common Dimension       : {common_dim}")
    print(f" Total Unique Dimensions     : {len(dimension_counts)}")

    print("\n" + "-" * 82)
    print(" CLASS DISTRIBUTION TABLE")
    print("-" * 82)
    print(f" {'ID':<4} | {'Class Name':<18} | {'Bounding Boxes':<16} | {'Images Containing Class'}")
    print("-" * 82)
    for cls_id in sorted(CLASS_MAPPING.keys()):
        cls_name = CLASS_MAPPING[cls_id]
        n_boxes = class_box_counts[cls_id]
        n_imgs = len(class_image_sets[cls_id])
        print(f" {cls_id:<4} | {cls_name:<18} | {n_boxes:<16,d} | {n_imgs:<10,d}")
    print("-" * 82)
    print(f" {'ALL':<4} | {'8 Defect Classes':<18} | {total_bounding_boxes:<16,d} | {total_images:<10,d}")
    print("-" * 82)

    print("\n" + "-" * 82)
    print(" STRUCTURE & SPLIT STATUS")
    print("-" * 82)
    print(f" Existing Train/Val/Test Subfolders : {'YES' if split_folders_found else 'NO (Flat 4,000-image repository)'}")
    print(f" data.yaml Detected                 : {'FOUND (' + data_yaml_path + ')' if data_yaml_found else 'NOT FOUND'}")
    print("=" * 82)


if __name__ == "__main__":
    inspect_wood_defects()
