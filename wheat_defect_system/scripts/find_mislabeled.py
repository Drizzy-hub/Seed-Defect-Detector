"""
find_mislabeled.py — Scan training crops for potentially mislabeled images
===========================================================================
Uses wheat_classifier.pt to predict each crop's label and flags any image
where the model's prediction disagrees with the folder it sits in.

USAGE:
    python wheat_defect_system/scripts/find_mislabeled.py
    python wheat_defect_system/scripts/find_mislabeled.py --move    # move suspects to review/
    python wheat_defect_system/scripts/find_mislabeled.py --conf 0.9  # only flag high-confidence mismatches
    python wheat_defect_system/scripts/find_mislabeled.py --skip-augmented  # originals only

Run order: run this BEFORE augment_data.py so you don't flag 8x the same bad image.

INTERPRETING RESULTS:
    A flagged image means the classifier strongly disagrees with the label.
    This is either:
      (a) a genuinely mislabeled crop — move it to the correct folder, or delete it
      (b) a genuinely ambiguous seed — acceptable to keep or delete
    Review flagged images manually before retraining.
"""

import argparse
import shutil
from pathlib import Path

SCRIPT_DIR    = Path(__file__).parent
SYSTEM_DIR    = SCRIPT_DIR.parent
ROOT_DIR      = SYSTEM_DIR.parent

CLASSIFIER_PT = ROOT_DIR / "wheat_classifier_android.pt"   # latest trained model
FALLBACK_PT   = SYSTEM_DIR / "models" / "wheat_classifier.pt"
CROPS_DIR     = SYSTEM_DIR / "data" / "crops"
REVIEW_DIR    = SYSTEM_DIR / "data" / "mislabeled_review"

CLASSES       = ["broken", "whole"]
IMG_EXTS      = {".jpg", ".jpeg", ".png", ".bmp"}
AUG_SUFFIXES  = ("_rot90", "_rot180", "_rot270", "_fliph", "_flipv", "_bright", "_dark")


def load_model():
    from ultralytics import YOLO
    if CLASSIFIER_PT.exists():
        print(f"Using model: {CLASSIFIER_PT}")
        return YOLO(str(CLASSIFIER_PT))
    if FALLBACK_PT.exists():
        print(f"Using model: {FALLBACK_PT}")
        return YOLO(str(FALLBACK_PT))
    raise FileNotFoundError(
        f"Classifier not found at {CLASSIFIER_PT} or {FALLBACK_PT}.\n"
        "Run train_classifier.py first."
    )


def scan_class(model, true_label: str, skip_augmented: bool, conf_threshold: float):
    """Run classifier over all crops in crops/<true_label>/ and return mislabeled paths."""
    source_dir = CROPS_DIR / true_label
    if not source_dir.exists():
        print(f"  Warning: {source_dir} not found, skipping.")
        return []

    images = [
        p for p in source_dir.glob("*.jpg")
        if p.suffix.lower() in IMG_EXTS
        and not (skip_augmented and p.stem.endswith(AUG_SUFFIXES))
    ]

    if not images:
        print(f"  No images found in {source_dir}")
        return []

    mislabeled = []
    for img_path in images:
        result = model.predict(source=str(img_path), verbose=False)
        if not result:
            continue

        probs      = result[0].probs
        pred_idx   = probs.top1
        pred_conf  = probs.top1conf.item()
        pred_label = model.names[pred_idx]

        if pred_label != true_label and pred_conf >= conf_threshold:
            mislabeled.append((img_path, true_label, pred_label, pred_conf))

    return mislabeled


def move_to_review(suspects):
    """Copy flagged images to data/mislabeled_review/<predicted_label>/."""
    for img_path, true_label, pred_label, conf in suspects:
        dest_dir = REVIEW_DIR / f"labeled_{true_label}_predicted_{pred_label}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dest_dir / img_path.name)


def main():
    parser = argparse.ArgumentParser(
        description="Find potentially mislabeled seed crops using the trained classifier."
    )
    parser.add_argument(
        "--conf", type=float, default=0.80,
        help="Min classifier confidence to flag a mismatch (default: 0.80)"
    )
    parser.add_argument(
        "--move", action="store_true",
        help="Copy flagged images to data/mislabeled_review/ for manual inspection"
    )
    parser.add_argument(
        "--skip-augmented", action="store_true",
        help="Only scan original images, skip augmented variants"
    )
    args = parser.parse_args()

    print("=" * 55)
    print("Mislabel Scanner — Wheat Defect Crops")
    print("=" * 55)
    print(f"Confidence threshold : {args.conf:.0%}")
    print(f"Skip augmented       : {args.skip_augmented}")
    print(f"Move suspects        : {args.move}")
    print()

    model = load_model()

    all_suspects = []
    for label in CLASSES:
        print(f"\nScanning '{label}' crops...")
        suspects = scan_class(model, label, args.skip_augmented, args.conf)
        print(f"  Scanned — {len(suspects)} suspect(s) found")
        for img_path, true_label, pred_label, conf in suspects:
            print(f"    {img_path.name}  →  predicted '{pred_label}' ({conf:.1%})")
        all_suspects.extend(suspects)

    print("\n" + "=" * 55)
    print(f"Total suspects: {len(all_suspects)}")

    if all_suspects and args.move:
        move_to_review(all_suspects)
        print(f"Copied to: {REVIEW_DIR}")
        print("\nReview the images manually:")
        print("  - If genuinely mislabeled → delete from crops/ or move to correct folder")
        print("  - If ambiguous but correctly labeled → delete from review/ and keep original")

    if not all_suspects:
        print("No mislabeled crops found — training data looks clean.")

    print("\nNext step: python scripts/augment_data.py")


if __name__ == "__main__":
    main()
