"""
Module 2: Wood Defect Detection - Single Image Prediction Tool
==============================================================
Performs wood surface defect detection on a single image using the
trained baseline YOLOv8n model (runs/wood_defect_yolov8/exp1_yolov8n/weights/best.pt).

Key Features:
- Loads the pre-trained weights without modifying or retraining the model.
- Maps detected class IDs to the official 8 wood defect categories.
- Outputs detailed detection results: class name, confidence score, and bounding boxes.
- Clarifies that confidence is a model score, not a calibrated statistical probability.
- Generates and saves an annotated visualization in a dedicated inference directory.
- Supports Apple Silicon MPS acceleration with automatic CPU fallback.

Usage:
    python3 scripts/predict_wood_defects.py <path_to_image> [options]

Examples:
    python3 scripts/predict_wood_defects.py data/wood_defects_yolo/images/test/0001.jpg
    python3 scripts/predict_wood_defects.py my_wood.jpg --conf 0.30 --device cpu
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Any, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Project Base Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "runs", "wood_defect_yolov8", "exp1_yolov8n", "weights", "best.pt"
)
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "runs", "wood_defect_yolov8", "inference")

# Official 8 Wood Defect Classes (Dataset Benchmark Mapping)
DEFECT_CLASSES = {
    0: "Quartzity",
    1: "Live_Knot",
    2: "Marrow",
    3: "Resin",
    4: "Dead_Knot",
    5: "Knot_with_crack",
    6: "Knot_missing",
    7: "Crack",
}


def get_default_device() -> str:
    """Returns 'mps' if Apple Silicon MPS is available, else 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict_wood_defects(
    image_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    device: Optional[str] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    save_annotated: bool = True,
) -> Dict[str, Any]:
    """
    Runs YOLOv8 defect detection inference on a single wood surface image.

    Parameters:
        image_path (str): Path to input image file.
        model_path (str): Path to trained YOLOv8 weights (.pt file).
        conf_threshold (float): Minimum confidence threshold for detections (0.0 to 1.0).
        iou_threshold (float): NMS IoU threshold (0.0 to 1.0).
        imgsz (int): Inference image dimension.
        device (str, optional): Compute device ('mps', 'cpu', 'cuda'). Defaults to auto-detection.
        output_dir (str): Directory where annotated prediction images will be saved.
        save_annotated (bool): Whether to render and save the annotated image.

    Returns:
        Dict[str, Any]: Structured detection results containing defect list,
                        coordinates, confidences, and saved output paths.
    """
    # 1. Validate Image Path
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: '{image_path}'")

    if not os.path.isfile(image_path):
        raise ValueError(f"Provided image path is not a regular file: '{image_path}'")

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    ext = os.path.splitext(image_path)[1].lower()
    if ext not in valid_extensions:
        raise ValueError(
            f"Unsupported image file format '{ext}'. Supported formats: {sorted(valid_extensions)}"
        )

    # 2. Validate Model Path
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model checkpoint not found at: '{model_path}'.\n"
            "Ensure Module 2.4 training has been executed and best.pt exists."
        )

    # 3. Read image to check validity & dimensions
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read or decode image file: '{image_path}'")
    orig_height, orig_width = img_bgr.shape[:2]

    # 4. Resolve Device
    if device is None or device.lower() == "auto":
        target_device = get_default_device()
    else:
        target_device = device.lower()

    # 5. Load Trained Model (Inference Mode Only - Never Retrains)
    try:
        model = YOLO(model_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model from '{model_path}': {e}")

    # 6. Run Inference
    t0 = time.time()
    try:
        results = model.predict(
            source=image_path,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            device=target_device,
            verbose=False,
            save=False,
        )
    except Exception as e:
        # Fallback to CPU if MPS encounters an error
        if target_device == "mps":
            print("[Warning] MPS inference failed, falling back to CPU...", file=sys.stderr)
            target_device = "cpu"
            results = model.predict(
                source=image_path,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=imgsz,
                device="cpu",
                verbose=False,
                save=False,
            )
        else:
            raise RuntimeError(f"Inference execution failed: {e}")
    inference_time_ms = (time.time() - t0) * 1000

    # 7. Parse Detections
    detections: List[Dict[str, Any]] = []
    first_result = results[0]

    if first_result.boxes is not None and len(first_result.boxes) > 0:
        boxes = first_result.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            cls_name = DEFECT_CLASSES.get(cls_id, f"Class_{cls_id}")

            # Bounding box in pixel coordinates: [xmin, ymin, xmax, ymax]
            xyxy = boxes.xyxy[i].cpu().numpy().tolist()
            xmin, ymin, xmax, ymax = [round(float(v), 2) for v in xyxy]

            # Bounding box in normalized YOLO coordinates: [x_center, y_center, width, height]
            xywhn = boxes.xywhn[i].cpu().numpy().tolist()
            x_c_norm, y_c_norm, w_norm, h_norm = [round(float(v), 4) for v in xywhn]

            # Width and height in pixels
            width_px = round(xmax - xmin, 2)
            height_px = round(ymax - ymin, 2)

            detections.append({
                "detection_index": i + 1,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "confidence_percent": round(conf * 100, 2),
                "bbox_pixel": {
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                    "width": width_px,
                    "height": height_px,
                },
                "bbox_normalized": {
                    "x_center": x_c_norm,
                    "y_center": y_c_norm,
                    "width": w_norm,
                    "height": h_norm,
                },
            })

    # 8. Render & Save Annotated Image
    annotated_image_path = None
    if save_annotated:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_filename = f"{base_name}_defect_pred.jpg"
        annotated_image_path = os.path.join(output_dir, out_filename)

        # Draw custom clean bounding boxes and labels
        annotated_img = img_bgr.copy()
        
        # Color palette for 8 defect classes (BGR format)
        COLOR_PALETTE = [
            (255, 178, 50),   # 0 Quartzity (Cyan/Gold)
            (0, 200, 0),      # 1 Live_Knot (Green)
            (200, 100, 0),    # 2 Marrow (Blue)
            (0, 165, 255),    # 3 Resin (Orange)
            (0, 0, 220),      # 4 Dead_Knot (Red)
            (180, 0, 180),    # 5 Knot_with_crack (Magenta)
            (128, 128, 128),  # 6 Knot_missing (Gray)
            (0, 230, 255),    # 7 Crack (Yellow)
        ]

        for det in detections:
            bbox = det["bbox_pixel"]
            cid = det["class_id"]
            color = COLOR_PALETTE[cid % len(COLOR_PALETTE)]
            x1, y1, x2, y2 = int(bbox["xmin"]), int(bbox["ymin"]), int(bbox["xmax"]), int(bbox["ymax"])

            # Bounding box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness=2)

            # Label text
            label = f"{det['class_name']} {det['confidence_percent']:.1f}%"
            font_scale = 0.5
            font_thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            
            # Label background box
            label_y1 = max(0, y1 - th - baseline - 4)
            label_y2 = y1
            cv2.rectangle(annotated_img, (x1, label_y1), (x1 + tw + 6, label_y2), color, cv2.FILLED)
            cv2.putText(
                annotated_img,
                label,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness=font_thickness,
                lineType=cv2.LINE_AA,
            )

        cv2.imwrite(annotated_image_path, annotated_img)

    return {
        "image_path": os.path.abspath(image_path),
        "filename": os.path.basename(image_path),
        "image_dimensions": {"width": orig_width, "height": orig_height},
        "model_path": os.path.abspath(model_path),
        "device_used": target_device,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "inference_time_ms": round(inference_time_ms, 2),
        "total_detections": len(detections),
        "detections": detections,
        "annotated_image_path": annotated_image_path,
    }


def print_prediction_report(res: Dict[str, Any]) -> None:
    """Formats and prints a clean, detailed CLI prediction report."""
    print("\n" + "=" * 70)
    print(" WOOD DEFECT DETECTION REPORT (YOLOv8n BASELINE) ")
    print("=" * 70)
    print(f" Image File          : {res['filename']}")
    print(f" Full Image Path     : {res['image_path']}")
    print(f" Dimensions          : {res['image_dimensions']['width']} x {res['image_dimensions']['height']} px")
    print(f" Model Checkpoint    : {os.path.basename(res['model_path'])}")
    print(f" Compute Device      : {res['device_used'].upper()}")
    print(f" Confidence Threshold: {res['conf_threshold']:.2f}")
    print(f" Inference Time      : {res['inference_time_ms']:.2f} ms")
    print(f" Total Defect Boxes  : {res['total_detections']}")
    print("-" * 70)

    if res["total_detections"] == 0:
        print(" [RESULT] No wood defects detected above confidence threshold.")
        print(f"          (Wood surface appears clear or defects are below conf {res['conf_threshold']:.2f})")
    else:
        print(" DETECTED DEFECTS:")
        print(" Index | Class Name       | Class ID | Confidence | Bounding Box [xmin, ymin, xmax, ymax]")
        print(" -------------------------------------------------------------------------------------")
        for det in res["detections"]:
            b = det["bbox_pixel"]
            bbox_str = f"[{b['xmin']:6.1f}, {b['ymin']:6.1f}, {b['xmax']:6.1f}, {b['ymax']:6.1f}] px"
            print(
                f" #{det['detection_index']:<4} | "
                f"{det['class_name']:<16} | "
                f"{det['class_id']:<8} | "
                f"{det['confidence_percent']:5.1f}%     | "
                f"{bbox_str}"
            )

        print("\n [NOTE ON CONFIDENCE]")
        print(" - Confidence scores represent raw model prediction scores (0.0 to 1.0),")
        print("   reflecting feature activation and objectness confidence.")
        print(" - Confidence is NOT a calibrated statistical probability.")

    if res.get("annotated_image_path"):
        print("-" * 70)
        print(f" Annotated Image Saved: {res['annotated_image_path']}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Detect wood surface defects on a single image using the trained YOLOv8n baseline model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example Commands:
  # Standard inference using default settings
  python3 scripts/predict_wood_defects.py data/wood_defects_yolo/images/test/0001.jpg

  # Custom confidence threshold and output directory
  python3 scripts/predict_wood_defects.py path/to/image.jpg --conf 0.35 --output-dir runs/wood_defect_yolov8/inference/

  # Force CPU execution
  python3 scripts/predict_wood_defects.py path/to/image.jpg --device cpu
        """,
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the wood surface image (JPEG, PNG, BMP, etc.)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to YOLOv8 weights (.pt file). Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for defect detections (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cpu", "cuda"],
        help="Compute device: 'auto' (detects MPS), 'mps', or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save annotated images (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save the annotated image to disk",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()

    try:
        result = predict_wood_defects(
            image_path=args.image_path,
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            device=None if args.device == "auto" else args.device,
            output_dir=args.output_dir,
            save_annotated=not args.no_save,
        )
        print_prediction_report(result)
    except Exception as err:
        print("\n" + "=" * 70, file=sys.stderr)
        print(" ERROR: Defect Prediction Failed", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print(f" {err}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
