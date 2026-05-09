"""
Wheat Defect Classifier Training Script
- Splits crops into train/val sets
- Trains YOLOv8 classification model

Run from wheat_defect_system folder:
    python scripts/train_classifier.py
"""

import os
import sys
import shutil
import random
from pathlib import Path

# Add parent directory to path for imports
SYSTEM_DIR = Path(__file__).parent.parent
ROOT_DIR = SYSTEM_DIR.parent

sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO

# Configuration - paths relative to wheat_defect_system
DATA_DIR = SYSTEM_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
DATASET_DIR = DATA_DIR / "dataset"
MODELS_DIR = SYSTEM_DIR / "models"

# Training settings
TRAIN_SPLIT = 0.8  # 80% train, 20% val
RANDOM_SEED = 42
MODEL_SIZE = str(MODELS_DIR / "wheat_classifier.pt")  # Fine-tune from existing model
EPOCHS = 25
IMAGE_SIZE = 224  # Standard classification size
BATCH_SIZE = 32


def create_dataset_split():
    """Split crops into train/val sets."""
    print("Creating train/val split...")

    random.seed(RANDOM_SEED)

    # Clear old split if it exists
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
        print("  Cleared old dataset split.")

    # Create directory structure
    for split in ["train", "val"]:
        for label in ["broken", "whole"]:
            (DATASET_DIR / split / label).mkdir(parents=True, exist_ok=True)

    # Process each class
    for label in ["broken", "whole"]:
        source_dir = CROPS_DIR / label
        if not source_dir.exists():
            print(f"  Warning: {source_dir} not found, skipping...")
            continue

        images = list(source_dir.glob("*.jpg"))
        random.shuffle(images)

        split_idx = int(len(images) * TRAIN_SPLIT)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # Copy to train
        for img in train_images:
            shutil.copy2(img, DATASET_DIR / "train" / label / img.name)

        # Copy to val
        for img in val_images:
            shutil.copy2(img, DATASET_DIR / "val" / label / img.name)

        print(f"  {label}: {len(train_images)} train, {len(val_images)} val")

    print(f"\nDataset created at: {DATASET_DIR}")
    return DATASET_DIR


def train_classifier(dataset_path: Path):
    """Train YOLOv8 classification model."""
    print("\n" + "=" * 50)
    print("Training Wheat Defect Classifier")
    print("=" * 50)

    # Load pretrained classification model
    model = YOLO(MODEL_SIZE)

    # Train
    results = model.train(
        data=str(dataset_path),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=str(SYSTEM_DIR / "training_logs"),
        name="run",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=RANDOM_SEED,
        # Online augmentation parameters
        degrees=15,     # Random rotation up to +/-15 degrees
        flipud=0.5,     # 50% chance vertical flip
        hsv_v=0.4,      # Brightness variation ±40% — handles poor lighting
        hsv_s=0.7,      # Saturation variation ±70% — handles colour shifts
    )

    return results


def save_best_model():
    """Copy best model to models directory."""
    source = SYSTEM_DIR / "training_logs" / "run" / "weights" / "best.pt"
    dest = MODELS_DIR / "wheat_classifier.pt"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if source.exists():
        shutil.copy2(source, dest)
        print(f"\nBest model saved to: {dest}")
    else:
        print(f"\nWarning: Could not find trained model at {source}")


def evaluate_model():
    """Evaluate the trained model."""
    print("\n" + "=" * 50)
    print("Evaluating Model")
    print("=" * 50)

    # Load best model
    best_model_path = MODELS_DIR / "wheat_classifier.pt"

    if not best_model_path.exists():
        print(f"Model not found at {best_model_path}")
        return

    model = YOLO(str(best_model_path))

    # Validate
    metrics = model.val(data=str(DATASET_DIR))

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    print(f"\nBest model saved to: {best_model_path}")
    print("\nTo use in inference:")
    print("    python scripts/run_inference.py --source your_image.jpg")


def main():
    print("=" * 50)
    print("Wheat Defect Classifier Setup")
    print("=" * 50)

    # Check if crops exist
    if not CROPS_DIR.exists():
        print(f"ERROR: Crops directory not found at {CROPS_DIR}")
        print("Please run process_data.py first.")
        return

    broken_count = len(list((CROPS_DIR / "broken").glob("*.jpg"))) if (CROPS_DIR / "broken").exists() else 0
    whole_count = len(list((CROPS_DIR / "whole").glob("*.jpg"))) if (CROPS_DIR / "whole").exists() else 0

    print(f"\nFound crops:")
    print(f"  Broken: {broken_count}")
    print(f"  Whole:  {whole_count}")
    print(f"  Total:  {broken_count + whole_count}")

    if broken_count == 0 and whole_count == 0:
        print("\nNo crops found. Please run process_data.py first.")
        return

    # Create dataset split
    dataset_path = create_dataset_split()

    # Train model
    train_classifier(dataset_path)

    # Save best model
    save_best_model()

    # Evaluate
    evaluate_model()


if __name__ == "__main__":
    main()
