"""
Wood Defect YOLOv8 Dataset Preparation Pipeline (Module 2.2)
============================================================
Creates a standardized YOLOv8 dataset structure in data/wood_defects_yolo/
from data/wood_defects_raw/.

1. Reproducible 70/15/15 train/val/test split (Seed: 42):
   - Train      : 2,800 images (70%)
   - Validation :   600 images (15%)
   - Test       :   600 images (15%)
   - Total      : 4,000 images (100%)

2. Filters 77 zero-height artifact bounding boxes while preserving all 9,134 valid boxes.
3. Generates data/wood_defects_yolo/data.yaml.
4. Generates data/wood_defects_yolo/split_manifest.csv.
5. Keeps raw data in data/wood_defects_raw/ completely untouched.
"""

import csv
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "wood_defects_raw")
YOLO_DIR = os.path.join(DATA_DIR, "wood_defects_yolo")

RANDOM_SEED = 42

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


def find_raw_dirs() -> Tuple[str, str]:
    """
    Finds the exact image and label subdirectories within data/wood_defects_raw.
    """
    img_dir = None
    lbl_dir = None

    for root, dirs, files in os.walk(RAW_DIR):
        if any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in files) and img_dir is None:
            img_dir = root
        if any(f.lower().endswith(".txt") and f.lower() not in ["classes.txt", "_classes.txt"] for f in files) and lbl_dir is None:
            lbl_dir = root

    if not img_dir or not lbl_dir:
        raise FileNotFoundError(f"Could not locate raw images and labels in {RAW_DIR}")

    return img_dir, lbl_dir


def prepare_yolo_dataset():
    print("=" * 82)
    print(" MODULE 2.2: PREPARING WOOD DEFECT YOLOV8 DATASET ")
    print("=" * 82)

    raw_img_dir, raw_lbl_dir = find_raw_dirs()
    print(f" Source Images : {raw_img_dir}")
    print(f" Source Labels : {raw_lbl_dir}")
    print(f" Output Target : {YOLO_DIR}")
    print(f" Random Seed   : {RANDOM_SEED}")
    print(f" Split Ratio   : 70% Train (2,800) | 15% Val (600) | 15% Test (600)")

    # 1. Create directory structure
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

    # 2. Gather all image files
    all_img_files = sorted([
        f for f in os.listdir(raw_img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith(".")
    ])
    total_images = len(all_img_files)
    assert total_images == 4000, f"Expected 4,000 raw images, found {total_images}"

    # 3. Deterministic Shuffle with Seed 42
    rng = random.Random(RANDOM_SEED)
    shuffled_files = all_img_files.copy()
    rng.shuffle(shuffled_files)

    n_train = int(round(total_images * 0.70))  # 2800
    n_val = int(round(total_images * 0.15))    # 600
    n_test = total_images - n_train - n_val    # 600

    splits_dict = {
        "train": shuffled_files[:n_train],
        "val": shuffled_files[n_train:n_train + n_val],
        "test": shuffled_files[n_train + n_val:],
    }

    print("\n Partition Sizes:")
    for s_name, s_files in splits_dict.items():
        print(f"  - {s_name:<8}: {len(s_files):,d} images ({(len(s_files)/total_images)*100:.1f}%)")

    # 4. Process and Copy Files into Splits
    manifest_rows = []
    total_valid_boxes = 0
    total_removed_boxes = 0
    images_with_removed_boxes = 0
    images_with_only_invalid_boxes = 0
    split_box_counts = defaultdict(Counter)
    split_class_img_counts = defaultdict(lambda: defaultdict(set))

    for split_name, img_list in splits_dict.items():
        dst_img_dir = os.path.join(YOLO_DIR, "images", split_name)
        dst_lbl_dir = os.path.join(YOLO_DIR, "labels", split_name)

        for img_fn in img_list:
            basename = os.path.splitext(img_fn)[0]
            lbl_fn = f"{basename}.txt"

            src_img_path = os.path.join(raw_img_dir, img_fn)
            src_lbl_path = os.path.join(raw_lbl_dir, lbl_fn)

            dst_img_path = os.path.join(dst_img_dir, img_fn)
            dst_lbl_path = os.path.join(dst_lbl_dir, lbl_fn)

            # Copy Image (Untouched byte-for-byte)
            shutil.copy2(src_img_path, dst_img_path)

            # Read & Filter Labels
            valid_lines = []
            num_valid = 0
            num_removed = 0
            classes_in_img = []

            if os.path.exists(src_lbl_path):
                with open(src_lbl_path, "r", encoding="utf-8") as fp:
                    raw_lines = [l.strip() for l in fp.readlines() if l.strip()]

                for raw_line in raw_lines:
                    tokens = raw_line.split()
                    if len(tokens) >= 5:
                        try:
                            cls_id = int(tokens[0])
                            xc = float(tokens[1])
                            yc = float(tokens[2])
                            w = float(tokens[3])
                            h = float(tokens[4])

                            # Bounding box validity check
                            is_valid = (
                                cls_id in CLASS_MAPPING and
                                (0.0 <= xc <= 1.0) and
                                (0.0 <= yc <= 1.0) and
                                (0.0 < w <= 1.0) and
                                (0.0 < h <= 1.0)
                            )

                            if is_valid:
                                valid_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                                num_valid += 1
                                classes_in_img.append(CLASS_MAPPING[cls_id])
                                split_box_counts[split_name][cls_id] += 1
                                split_class_img_counts[split_name][cls_id].add(basename)
                            else:
                                num_removed += 1
                        except ValueError:
                            num_removed += 1
                    else:
                        num_removed += 1

            # Write cleaned YOLO label file
            with open(dst_lbl_path, "w", encoding="utf-8") as fp_out:
                if valid_lines:
                    fp_out.write("\n".join(valid_lines) + "\n")

            total_valid_boxes += num_valid
            total_removed_boxes += num_removed

            if num_removed > 0:
                images_with_removed_boxes += 1
                if num_valid == 0:
                    images_with_only_invalid_boxes += 1

            manifest_rows.append({
                "source_image_filename": img_fn,
                "split": split_name,
                "source_label_filename": lbl_fn,
                "num_valid_boxes": num_valid,
                "num_removed_invalid_boxes": num_removed,
                "classes_present": ";".join(sorted(list(set(classes_in_img)))),
                "destination_image_path": os.path.relpath(dst_img_path, PROJECT_ROOT),
                "destination_label_path": os.path.relpath(dst_lbl_path, PROJECT_ROOT),
            })

    # 5. Write data.yaml
    yaml_path = os.path.join(YOLO_DIR, "data.yaml")
    yaml_content = f"""# Wood Defect Detection Dataset Configuration for YOLOv8
# Benchmark: Large Scale Image Dataset of Wood Surface Defects (4,000 Images)

path: data/wood_defects_yolo
train: images/train
val: images/val
test: images/test

names:
  0: Quartzity
  1: Live_Knot
  2: Marrow
  3: Resin
  4: Dead_Knot
  5: Knot_with_crack
  6: Knot_missing
  7: Crack
"""
    with open(yaml_path, "w", encoding="utf-8") as f_yaml:
        f_yaml.write(yaml_content)

    # 6. Write Split Manifest CSV
    manifest_path = os.path.join(YOLO_DIR, "split_manifest.csv")
    fieldnames = [
        "source_image_filename",
        "split",
        "source_label_filename",
        "num_valid_boxes",
        "num_removed_invalid_boxes",
        "classes_present",
        "destination_image_path",
        "destination_label_path",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n" + "=" * 82)
    print(" DATASET PREPARATION SUMMARY")
    print("=" * 82)
    print(f" Total Processed Images      : {len(manifest_rows):,}")
    print(f" Total Valid Bounding Boxes   : {total_valid_boxes:,}")
    print(f" Total Removed Invalid Boxes : {total_removed_boxes:,}")
    print(f" Images with Removed Boxes   : {images_with_removed_boxes:,}")
    print(f" Images with Only Inv Boxes  : {images_with_only_invalid_boxes:,}")
    print(f" data.yaml Created           : {yaml_path}")
    print(f" Manifest CSV Created        : {manifest_path}")

    print("\n Split Bounding Box Distribution:")
    print(f" {'ID':<4} | {'Class Name':<18} | {'Train':<10} | {'Val':<10} | {'Test':<10} | {'Total':<10}")
    print("-" * 72)
    for cls_id in sorted(CLASS_MAPPING.keys()):
        cls_name = CLASS_MAPPING[cls_id]
        tr = split_box_counts["train"][cls_id]
        va = split_box_counts["val"][cls_id]
        te = split_box_counts["test"][cls_id]
        tot = tr + va + te
        print(f" {cls_id:<4} | {cls_name:<18} | {tr:<10d} | {va:<10d} | {te:<10d} | {tot:<10d}")
    print("-" * 72)
    print(f" {'ALL':<4} | {'8 Defect Classes':<18} | {sum(split_box_counts['train'].values()):<10d} | {sum(split_box_counts['val'].values()):<10d} | {sum(split_box_counts['test'].values()):<10d} | {total_valid_boxes:<10d}")
    print("=" * 82)


if __name__ == "__main__":
    prepare_yolo_dataset()
