"""
retrain_classifier.py — Fine-tune wheat_classifier.pt on phone seed crops
==========================================================================
USAGE:
    python wheat_defect_system/scripts/retrain_classifier.py \\
        --crops wheat_defect_system/data/phone_crops/

    The --crops directory must contain two sub-folders:
        broken/    seed crops from phone photos that are broken
        whole/     seed crops from phone photos that are whole

HOW TO GET PHONE CROPS:
    Option A — photos of pure trays (easiest):
        1. Use the app 💾 button to save phone photos of a tray of ALL broken seeds
        2. Do the same for a tray of ALL whole seeds
        3. Transfer photos to PC
        4. Run:
               python wheat_defect_system/scripts/extract_crops.py \\
                   --broken path/to/broken_photos/ \\
                   --whole  path/to/whole_photos/ \\
                   --output wheat_defect_system/data/phone_crops/
           This runs the detector and saves labelled crops automatically.

    Option B — mixed trays (more effort):
        1. Save photos with app 💾 button
        2. Transfer to PC, run extract_crops.py without labels
        3. Manually drag crops into broken/ and whole/ subfolders

WHAT IT DOES:
    1. Validates crops directory (both broken/ and whole/ must be non-empty)
    2. Optionally mixes with original crops from data/crops/ (--mix flag)
    3. Creates 80/20 train/val split
    4. Fine-tunes wheat_classifier.pt with low LR (lr=0.0001) for few epochs
    5. Exports to ONNX (opset 12, fixed batch 1, simplified)
    6. Copies classifier.onnx → mobile_app/Resources/Raw/classifier.onnx
       → Rebuild and redeploy the MAUI app to use the improved model

NOTES:
    - Start with 20–50 crops per class; 100+ per class is ideal
    - --mix blends new phone crops with original lab crops to prevent forgetting
    - Without --mix the model trains only on new data; good for large phone datasets
    - After fine-tuning, rebuild the app: see CodebaseDocumentation.MD

REQUIREMENTS:
    pip install ultralytics onnx
    Activate the project venv first: venv\\Scripts\\activate
"""

import argparse
import random
import shutil
from pathlib import Path

import yaml

# ── Path constants ────────────────────────────────────────────────────────────
SCRIPT_DIR        = Path(__file__).parent
SYSTEM_DIR        = SCRIPT_DIR.parent
ROOT_DIR          = SYSTEM_DIR.parent

CLASSIFIER_PT     = SYSTEM_DIR / "models" / "wheat_classifier.pt"
ORIGINAL_CROPS    = SYSTEM_DIR / "data" / "crops"
MODELS_DIR        = SYSTEM_DIR / "models"
TRAINING_LOGS     = SYSTEM_DIR / "training_logs"
MAUI_ASSETS_DIR   = ROOT_DIR / "mobile_app" / "Resources" / "Raw"

# ── Fine-tuning defaults ──────────────────────────────────────────────────────
DEFAULT_EPOCHS  = 30
DEFAULT_IMGSZ   = 224
DEFAULT_BATCH   = 16
DEFAULT_NAME    = "cls_phone_ft"
DEFAULT_LR      = 0.0001    # low LR for fine-tuning (vs 0.01 for full training)
OPSET           = 12

IMG_EXTS        = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES         = ["broken", "whole"]


# ── Validation ────────────────────────────────────────────────────────────────

def check_prerequisites(crops_dir: Path):
    """Verify classifier checkpoint and phone crops exist."""
    if not CLASSIFIER_PT.exists():
        raise FileNotFoundError(
            f"Classifier not found: {CLASSIFIER_PT}\n"
            "Make sure wheat_classifier.pt exists in wheat_defect_system/models/."
        )

    counts = {}
    for cls in CLASSES:
        cls_dir = crops_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Missing subfolder: {cls_dir}\n"
                f"The crops directory must contain both 'broken/' and 'whole/' subfolders."
            )
        imgs = [p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        if not imgs:
            raise ValueError(f"No images found in {cls_dir}")
        counts[cls] = len(imgs)

    print(f"  Phone crops found:")
    for cls, n in counts.items():
        print(f"    {cls}: {n}")
    if min(counts.values()) < 10:
        print(
            "  WARNING: fewer than 10 crops in one class. "
            "Results may be unreliable. Aim for 50+ per class."
        )
    return counts


# ── Dataset assembly ──────────────────────────────────────────────────────────

def build_dataset(crops_dir: Path, mix: bool, val_fraction: float = 0.2) -> Path:
    """
    Assemble a train/val dataset from phone crops, optionally mixed with
    the original lab crops.  Returns the path to the assembled dataset root.
    """
    dataset_dir = TRAINING_LOGS / DEFAULT_NAME / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val"):
        for cls in CLASSES:
            (dataset_dir / split / cls).mkdir(parents=True, exist_ok=True)

    def _copy_split(source_dir: Path, cls: str, prefix: str):
        imgs = [p for p in source_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        random.shuffle(imgs)
        n_val = max(1, int(len(imgs) * val_fraction))
        for i, img in enumerate(imgs):
            split = "val" if i < n_val else "train"
            dest  = dataset_dir / split / cls / f"{prefix}_{img.name}"
            shutil.copy2(img, dest)
        return len(imgs) - n_val, n_val   # train_count, val_count

    random.seed(42)
    totals = {"train": {}, "val": {}}

    for cls in CLASSES:
        tr, va = _copy_split(crops_dir / cls, cls, "phone")
        totals["train"][cls] = tr
        totals["val"][cls]   = va

        if mix and (ORIGINAL_CROPS / cls).exists():
            tr2, va2 = _copy_split(ORIGINAL_CROPS / cls, cls, "orig")
            totals["train"][cls] += tr2
            totals["val"][cls]   += va2

    print(f"\n  Dataset assembled at: {dataset_dir}")
    for split in ("train", "val"):
        for cls in CLASSES:
            print(f"    {split}/{cls}: {totals[split][cls]} images")

    return dataset_dir


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def run_fine_tuning(dataset_dir: Path, epochs: int, imgsz: int, batch: int) -> Path:
    """Fine-tune wheat_classifier.pt and return path to best checkpoint."""
    from ultralytics import YOLO

    print(f"\nFine-tuning {CLASSIFIER_PT.name}  ({epochs} epochs, lr={DEFAULT_LR})")

    model = YOLO(str(CLASSIFIER_PT))
    model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(TRAINING_LOGS),
        name=DEFAULT_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer="Adam",
        lr0=DEFAULT_LR,
        lrf=0.1,
        warmup_epochs=3,
        degrees=15,     # allow slight rotation augmentation
        flipud=0.5,
        hsv_v=0.4,      # Brightness variation ±40% — handles poor lighting
        hsv_s=0.7,      # Saturation variation ±70% — handles colour shifts
        verbose=True,
    )

    best_pt = TRAINING_LOGS / DEFAULT_NAME / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training finished but best.pt not found: {best_pt}")

    return best_pt


# ── Export + copy ─────────────────────────────────────────────────────────────

def save_and_export(best_pt: Path):
    """Copy checkpoint to models/, export to ONNX, push to MAUI assets."""
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    finetuned_pt = MODELS_DIR / "classifier_finetuned.pt"
    shutil.copy2(best_pt, finetuned_pt)
    print(f"\nCheckpoint saved: {finetuned_pt}")

    print("Exporting to ONNX…")
    model      = YOLO(str(finetuned_pt))
    export_path = model.export(
        format="onnx",
        imgsz=224,
        opset=OPSET,
        simplify=True,
        dynamic=False,
        half=False,
    )
    exported_onnx = Path(export_path)

    MAUI_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    maui_dest = MAUI_ASSETS_DIR / "classifier.onnx"
    shutil.copy2(exported_onnx, maui_dest)
    shutil.copy2(exported_onnx, MODELS_DIR / "classifier.onnx")

    print(f"ONNX exported  : {exported_onnx}")
    print(f"Copied to MAUI : {maui_dest}")


def print_final_instructions():
    print(
        f"\nFine-tuning complete.\n"
        f"  Fine-tuned model : {MODELS_DIR / 'classifier_finetuned.pt'}\n"
        f"  ONNX exported to : {MAUI_ASSETS_DIR / 'classifier.onnx'}\n"
        f"\nTo use the new classifier in the app:\n"
        f"  cd mobile_app\n"
        f"  dotnet build -t:Run -f net10.0-android -c Debug"
        f" -p:RuntimeIdentifier=android-arm64\n"
        f"\nIf accuracy is still poor:\n"
        f"  - Collect more whole-seed phone photos (aim for 100+ crops per class)\n"
        f"  - Re-run with --mix to blend phone and original lab crops\n"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune the wheat defect classifier on phone seed crops."
    )
    parser.add_argument(
        "--crops",
        required=True,
        type=Path,
        help="Directory containing broken/ and whole/ crop subfolders",
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help=f"Fine-tuning epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch", type=int, default=DEFAULT_BATCH,
        help=f"Batch size (default: {DEFAULT_BATCH})",
    )
    parser.add_argument(
        "--mix", action="store_true",
        help="Mix phone crops with original lab crops (recommended if <100 phone crops)",
    )
    args = parser.parse_args()

    print(f"Classifier : {CLASSIFIER_PT}")
    print(f"Crops dir  : {args.crops}")
    print(f"Mix orig.  : {args.mix}")
    print()

    print("Step 1/3 — Checking prerequisites…")
    check_prerequisites(args.crops)

    print("\nStep 2/3 — Assembling dataset…")
    dataset_dir = build_dataset(args.crops, mix=args.mix)

    print("\nStep 3/3 — Fine-tuning…")
    best_pt = run_fine_tuning(
        dataset_dir=dataset_dir,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=DEFAULT_IMGSZ,
    )

    save_and_export(best_pt)
    print_final_instructions()


if __name__ == "__main__":
    main()
