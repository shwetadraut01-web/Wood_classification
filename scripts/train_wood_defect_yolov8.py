"""
Module 2: Wood Defect Detection - YOLOv8 Training & Validation Script
=====================================================================
Executes the first baseline YOLOv8 object detection training run on the
4,000-image wood defect dataset across 8 defect classes.

Baseline Configuration:
- Model Architecture : yolov8n.pt (Nano variant, ~3.2M parameters)
- Dataset Config     : data/wood_defects_yolo/data.yaml
- Image Resolution   : 640 x 640
- Batch Size         : 16
- Epochs             : 50
- Hardware Device    : Apple Silicon MPS (GPU accelerated)
- Output Directory   : runs/wood_defect_yolov8/exp1_yolov8n/
"""

import os
import sys
import time
import torch
from ultralytics import YOLO

# Project Base Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_YAML = os.path.join(PROJECT_ROOT, "data", "wood_defects_yolo", "data.yaml")
OUTPUT_RUNS_DIR = os.path.join(PROJECT_ROOT, "runs", "wood_defect_yolov8")


def train_wood_defect_detector(
    data_yaml: str = DATA_YAML,
    model_variant: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "mps" if torch.backends.mps.is_available() else "cpu",
):
    """
    Initializes and trains YOLOv8 on the wood defects dataset, then runs validation
    on the held-out validation set using the best saved checkpoint.
    """
    print("=" * 82)
    print(" WOOD DEFECT DETECTION: YOLOV8 BASELINE TRAINING (EXP 1) ")
    print("=" * 82)
    print(f" Model Checkpoint : {model_variant}")
    print(f" Dataset Config   : {data_yaml}")
    print(f" Compute Device   : {device.upper()} (Apple Silicon MPS = {torch.backends.mps.is_available()})")
    print(f" Image Resolution : {imgsz} x {imgsz}")
    print(f" Batch Size       : {batch_size}")
    print(f" Epoch Count      : {epochs}")
    print(f" Runs Directory   : {OUTPUT_RUNS_DIR}")
    print("=" * 82)

    t_start = time.time()

    # 1. Initialize YOLOv8 Model with Pre-trained Weights
    print(f"\n[Step 1] Loading pre-trained base model: {model_variant}...")
    model = YOLO(model_variant)

    # 2. Execute Training Loop
    print(f"\n[Step 2] Starting {epochs} training epochs...")
    train_results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=OUTPUT_RUNS_DIR,
        name="exp1_yolov8n",
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        seed=42,
        exist_ok=True,
    )
    t_end = time.time()
    training_duration_sec = t_end - t_start

    print("\n" + "=" * 82)
    print(f" TRAINING FINISHED in {training_duration_sec / 60:.2f} minutes ({training_duration_sec:.1f} seconds)")
    print("=" * 82)

    # 3. Post-Training Validation Evaluation on VALIDATION Set
    best_weights_path = os.path.join(OUTPUT_RUNS_DIR, "exp1_yolov8n", "weights", "best.pt")
    if os.path.exists(best_weights_path):
        print(f"\n[Step 3] Evaluating best checkpoint on VALIDATION split ({best_weights_path})...")
        best_model = YOLO(best_weights_path)
        val_results = best_model.val(
            data=data_yaml,
            split="val",
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            plots=True,
            save_json=True,
        )
    else:
        val_results = None

    return train_results, val_results, training_duration_sec


if __name__ == "__main__":
    train_results, val_results, duration = train_wood_defect_detector()
