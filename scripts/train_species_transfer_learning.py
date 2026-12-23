"""
Wood Species Transfer Learning Classifier Training & Evaluation Pipeline
========================================================================
Implements modern deep transfer learning for 5 wood species:
- Oak, Pine, Walnut, Sheesham, Mahogany

Designed for:
- Free Cloud GPU Training (Google Colab / Kaggle) or local testing with PyTorch.
- Fine-grained multi-scale texture learning with high-resolution patch extraction.
- Cross-entropy loss with class weights to mitigate sample imbalance.
- Data augmentation: Random resized crops, affine rotation, color jitter, Gaussian blur.
- Exports trained model weights to `models/species_transfer_model.pt` for direct app inference.

Usage:
    python3 scripts/train_species_transfer_learning.py --epochs 15 --batch-size 32
"""

import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.verify_species_training_readiness import require_verified_species_labels

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "wood_species", "splits")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_OUTPUT_MODEL = os.path.join(MODELS_DIR, "species_transfer_model.pt")
DEFAULT_OUTPUT_META = os.path.join(MODELS_DIR, "species_transfer_metadata.json")

PROJECT_CLASSES = ["oak", "pine", "walnut", "sheesham", "mahogany"]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(PROJECT_CLASSES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(PROJECT_CLASSES)}


class WoodDataset(Dataset):
    """
    Dataset loader supporting fine-grained patch sampling and transformations.
    """

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []

        for cls_name in PROJECT_CLASSES:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.exists(cls_dir):
                continue
            label = CLASS_TO_IDX[cls_name]
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")) and not fname.startswith("."):
                    self.samples.append((os.path.join(cls_dir, fname), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_data_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs high-performance training & validation data transforms.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform


def build_model(num_classes: int = 5, backbone: str = "mobilenet_v3") -> nn.Module:
    """
    Builds a pretrained vision backbone adapted for wood species classification.
    """
    if backbone == "mobilenet_v3":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes)
        )
    elif backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes)
        )
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes)
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    return model


def calculate_class_weights(dataset: WoodDataset) -> torch.Tensor:
    """
    Calculates inverse class frequencies to handle dataset imbalance.
    """
    labels = [label for _, label in dataset.samples]
    counts = np.bincount(labels, minlength=len(PROJECT_CLASSES))
    total = len(labels)
    # Balanced weighting: total / (num_classes * count)
    weights = total / (len(PROJECT_CLASSES) * np.maximum(counts, 1).astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def train_species_model(
    data_dir: str = DATA_DIR,
    output_model_path: str = DEFAULT_OUTPUT_MODEL,
    output_meta_path: str = DEFAULT_OUTPUT_META,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    backbone: str = "mobilenet_v3",
    device_name: Optional[str] = None,
):
    require_verified_species_labels()
    print("=" * 80)
    print(" WOOD SPECIES TRANSFER LEARNING TRAINING PIPELINE")
    print("=" * 80)

    if device_name is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    print(f"Hardware Compute Device: {device}")
    print(f"Model Architecture     : {backbone} (Transfer Learning)")
    print(f"Target Species Classes : {PROJECT_CLASSES}")

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "validation")
    test_dir = os.path.join(data_dir, "test")

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        raise FileNotFoundError(f"Dataset split directories not found in '{data_dir}'")

    train_tf, val_tf = get_data_transforms(img_size=224)
    train_dataset = WoodDataset(train_dir, transform=train_tf)
    val_dataset = WoodDataset(val_dir, transform=val_tf)
    test_dataset = WoodDataset(test_dir, transform=val_tf) if os.path.exists(test_dir) else None

    print(f"Dataset Sample Counts  : Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset) if test_dataset else 'N/A'}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    class_weights = calculate_class_weights(train_dataset).to(device)
    print(f"Class Weights (Balanced): {dict(zip(PROJECT_CLASSES, [round(w.item(), 3) for w in class_weights]))}")

    model = build_model(num_classes=len(PROJECT_CLASSES), backbone=backbone).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print("\nStarting Training Loop...")
    print("-" * 80)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        # Train Phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += images.size(0)

        scheduler.step()

        # Val Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += images.size(0)

        train_acc = (train_correct / train_total) * 100.0 if train_total > 0 else 0.0
        val_acc = (val_correct / val_total) * 100.0 if val_total > 0 else 0.0
        epoch_time = time.time() - t0

        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] | "
              f"Train Loss: {train_loss/train_total:.4f}, Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss/val_total:.4f}, Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    print("-" * 80)
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

    # Load best weights
    model.load_state_dict(best_weights)
    model.eval()

    # Save Checkpoint
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    torch.save({
        "state_dict": best_weights,
        "backbone": backbone,
        "classes": PROJECT_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "best_val_accuracy": best_acc,
    }, output_model_path)
    print(f"[SAVED] Trained model checkpoint: {output_model_path}")

    # Evaluate on Test Split
    test_metrics = {}
    if test_dataset:
        from sklearn.metrics import classification_report, confusion_matrix
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(labels.numpy().tolist())

        report = classification_report(all_targets, all_preds, target_names=PROJECT_CLASSES, output_dict=True, digits=4)
        c_matrix = confusion_matrix(all_targets, all_preds).tolist()
        print("\nTest Split Classification Report:")
        print(classification_report(all_targets, all_preds, target_names=PROJECT_CLASSES, digits=4))

        test_metrics = {
            "classification_report": report,
            "confusion_matrix": c_matrix,
            "test_accuracy": report["accuracy"] * 100.0,
        }

    # Save Metadata
    metadata = {
        "model_type": "Deep Transfer Learning (PyTorch)",
        "backbone": backbone,
        "classes": PROJECT_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "img_size": 224,
        "best_val_accuracy_pct": round(best_acc, 2),
        "test_metrics": test_metrics,
        "training_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVED] Model metadata: {output_meta_path}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Wood Species Transfer Learning Model.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--backbone", type=str, default="mobilenet_v3", choices=["mobilenet_v3", "resnet18", "efficientnet_b0"], help="Backbone CNN architecture")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cpu', 'cuda', 'mps')")
    parser.add_argument("--output-model", type=str, default=DEFAULT_OUTPUT_MODEL, help="Output .pt model path")
    args = parser.parse_args()

    train_species_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        backbone=args.backbone,
        device_name=args.device,
        output_model_path=args.output_model,
    )
