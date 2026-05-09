"""
Data Augmentation Script for Wheat Defect Crops
- Generates rotated, flipped, and brightness-adjusted copies of crop images
- Expands dataset ~7x (original + 6 augmented variants per image)

Run from wheat_defect_system folder:
    python scripts/augment_data.py
"""

import cv2
import numpy as np
import random
from pathlib import Path

SYSTEM_DIR = Path(__file__).parent.parent
CROPS_DIR = SYSTEM_DIR / "data" / "crops"

RANDOM_SEED = 42


def augment_image(img):
    """Generate 7 augmented variants of an image.

    Returns dict of {suffix: augmented_image}.
    Variants: 3 rotations, 2 flips, 1 brightness/contrast, 1 dark (poor lighting).
    """
    augmented = {}

    # Rotations
    augmented["rot90"] = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    augmented["rot180"] = cv2.rotate(img, cv2.ROTATE_180)
    augmented["rot270"] = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Flips
    augmented["fliph"] = cv2.flip(img, 1)   # Horizontal
    augmented["flipv"] = cv2.flip(img, 0)   # Vertical

    # Deterministic seed per image so re-runs produce the same files
    rng = random.Random(hash(img.tobytes()[:100]) % (2**31))

    # Mild brightness/contrast adjustment
    alpha = rng.uniform(0.7, 1.3)
    beta  = rng.randint(-30, 30)
    augmented["bright"] = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Poor lighting simulation — significantly darker
    dark_alpha = rng.uniform(0.3, 0.6)
    dark_beta  = rng.randint(-60, -20)
    augmented["dark"] = cv2.convertScaleAbs(img, alpha=dark_alpha, beta=dark_beta)

    return augmented


def augment_class(label):
    """Augment all images for a given class (broken/whole)."""
    source_dir = CROPS_DIR / label
    if not source_dir.exists():
        print(f"  Warning: {source_dir} not found, skipping...")
        return 0

    # Get only original images (exclude previously augmented ones)
    suffixes = ("_rot90", "_rot180", "_rot270", "_fliph", "_flipv", "_bright", "_dark")
    originals = [
        img for img in source_dir.glob("*.jpg")
        if not img.stem.endswith(suffixes)
    ]

    created = 0
    for img_path in originals:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  Warning: Could not read {img_path.name}, skipping...")
            continue

        variants = augment_image(img)
        for suffix, aug_img in variants.items():
            out_name = f"{img_path.stem}_{suffix}.jpg"
            out_path = source_dir / out_name

            if not out_path.exists():
                cv2.imwrite(str(out_path), aug_img)
                created += 1

    return created


def main():
    print("=" * 50)
    print("Data Augmentation for Wheat Defect Crops")
    print("=" * 50)

    if not CROPS_DIR.exists():
        print(f"ERROR: Crops directory not found at {CROPS_DIR}")
        print("Please run process_data.py first.")
        return

    total_created = 0

    for label in ["broken", "whole"]:
        source_dir = CROPS_DIR / label
        if not source_dir.exists():
            continue

        # Count originals (before augmentation)
        suffixes = ("_rot90", "_rot180", "_rot270", "_fliph", "_flipv", "_bright", "_dark")
        originals = [
            img for img in source_dir.glob("*.jpg")
            if not img.stem.endswith(suffixes)
        ]
        print(f"\n{label}: {len(originals)} original images")

        created = augment_class(label)
        total_created += created

        # Count total after augmentation
        total = len(list(source_dir.glob("*.jpg")))
        print(f"  Created {created} new augmented images")
        print(f"  Total {label} images: {total}")

    print(f"\n{'=' * 50}")
    print(f"Total new images created: {total_created}")
    print("Augmentation complete!")
    print("\nNext step: Run train_classifier.py to retrain with augmented data.")


if __name__ == "__main__":
    main()
