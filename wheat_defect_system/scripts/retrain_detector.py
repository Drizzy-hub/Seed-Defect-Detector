"""
retrain_detector.py — Fine-tune best.pt on phone images and export to ONNX
===========================================================================
USAGE:
    python wheat_defect_system/scripts/retrain_detector.py \\
        --data wheat_defect_system/data/phone_labeled/data.yaml

    Optional flags:
        --epochs  25        (default: 25 — fine-tuning needs fewer than full training)
        --imgsz   640       (default: 640)
        --batch   8         (default: 8 — lower to 4 if you run out of GPU memory)
        --name    phone_ft  (run name in training_logs/)

WHAT IT DOES:
    1. Validates inputs and auto-splits train/val (80/20) if not already done
    2. Fine-tunes best.pt with frozen backbone (freeze=10) for efficiency
    3. Saves best checkpoint to wheat_defect_system/models/detector_finetuned.pt
    4. Exports to ONNX (opset=12, fixed batch=1, simplified)
    5. Copies detector.onnx to mobile_app/Resources/Raw/detector.onnx
       → Rebuild and redeploy the MAUI app to use the improved model

NOTE ON freeze=10:
    Only the detection head and neck are updated, not the backbone.
    This is ideal for small new datasets (dozens–hundreds of images) because
    it adapts to phone image style without forgetting wheat seed appearance.
    With 200+ images, try --freeze 0 for full fine-tuning.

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
SCRIPT_DIR      = Path(__file__).parent
SYSTEM_DIR      = SCRIPT_DIR.parent
ROOT_DIR        = SYSTEM_DIR.parent

DETECTOR_PT     = ROOT_DIR / "best.pt"
MODELS_DIR      = SYSTEM_DIR / "models"
TRAINING_LOGS   = SYSTEM_DIR / "training_logs"
MAUI_ASSETS_DIR = ROOT_DIR / "mobile_app" / "Resources" / "Raw"

# ── Fine-tuning defaults ──────────────────────────────────────────────────────
DEFAULT_EPOCHS  = 25
DEFAULT_IMGSZ   = 640
DEFAULT_BATCH   = 8
DEFAULT_NAME    = "phone_ft"
DEFAULT_FREEZE  = 10    # freeze first N backbone layers
OPSET           = 12

IMG_EXTS        = {".jpg", ".jpeg", ".png", ".bmp"}


# ── Validation ────────────────────────────────────────────────────────────────

def check_prerequisites(data_yaml: Path):
    """Verify best.pt and data.yaml exist, and that the images folder is non-empty."""
    if not DETECTOR_PT.exists():
        raise FileNotFoundError(
            f"Detector not found: {DETECTOR_PT}\n"
            "Make sure you are running from the project root."
        )

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found: {data_yaml}\n"
            "Run auto_label.py first to generate it."
        )

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(cfg.get("path", data_yaml.parent))
    train_rel    = cfg.get("train", "images")
    train_dir    = dataset_root / train_rel

    if not train_dir.exists():
        raise FileNotFoundError(f"Training images folder not found: {train_dir}")

    images = [p for p in train_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    if not images:
        raise ValueError(f"No images found in {train_dir}")

    print(f"  Found {len(images)} training images in {train_dir}")
    return cfg, dataset_root


# ── Train/val split ───────────────────────────────────────────────────────────

def split_train_val(data_yaml: Path, val_fraction: float = 0.2):
    """
    If train and val point to the same folder (as written by auto_label.py),
    move a random val_fraction of image+label pairs to a val/ subfolder
    and rewrite data.yaml. Idempotent — safe to call multiple times.
    """
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(cfg["path"])
    train_rel    = cfg.get("train", "images")
    val_rel      = cfg.get("val",   "images")

    if train_rel != val_rel:
        print("  Train/val already split — skipping split step.")
        return

    train_img_dir = dataset_root / train_rel
    val_img_dir   = dataset_root / "val" / "images"
    val_lbl_dir   = dataset_root / "val" / "labels"
    val_img_dir.mkdir(parents=True, exist_ok=True)
    val_lbl_dir.mkdir(parents=True, exist_ok=True)

    all_images = sorted(
        p for p in train_img_dir.iterdir()
        if p.suffix.lower() in IMG_EXTS
    )
    n_val = max(1, int(len(all_images) * val_fraction))
    random.seed(42)
    val_images = random.sample(all_images, n_val)

    train_lbl_dir = dataset_root / "labels"

    moved = 0
    for img_path in val_images:
        # Move image
        shutil.move(str(img_path), val_img_dir / img_path.name)

        # Move corresponding label if it exists
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.move(str(lbl_path), val_lbl_dir / lbl_path.name)

        moved += 1

    # Rewrite data.yaml with updated val path
    cfg["train"] = train_rel
    cfg["val"]   = "val/images"
    with open(data_yaml, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"  Split: moved {moved} images to val/ ({val_fraction:.0%} of dataset)")
    print(f"  Updated data.yaml: val = val/images")


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def run_fine_tuning(
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    run_name: str,
    freeze: int,
) -> Path:
    """Fine-tune best.pt and return the path to the best checkpoint."""
    from ultralytics import YOLO

    print(f"\nFine-tuning {DETECTOR_PT.name}  →  {run_name}")
    print(f"  epochs={epochs}  imgsz={imgsz}  batch={batch}  freeze={freeze}")

    model = YOLO(str(DETECTOR_PT))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        freeze=freeze,
        project=str(TRAINING_LOGS),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="SGD",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=2,
        hsv_v=0.4,      # Brightness variation ±40% — handles poor lighting
        hsv_s=0.7,      # Saturation variation ±70% — handles colour shifts
        verbose=True,
    )

    best_pt = TRAINING_LOGS / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training finished but best.pt not found: {best_pt}")

    return best_pt


# ── Export + copy ─────────────────────────────────────────────────────────────

def save_and_export(best_pt: Path):
    """Copy checkpoint to models/, export to ONNX, push to MAUI assets."""
    from ultralytics import YOLO

    # Save a local copy of the fine-tuned checkpoint
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    finetuned_pt = MODELS_DIR / "detector_finetuned.pt"
    shutil.copy2(best_pt, finetuned_pt)
    print(f"\nCheckpoint saved: {finetuned_pt}")

    # Export to ONNX
    print("Exporting to ONNX…")
    model = YOLO(str(finetuned_pt))
    export_path = model.export(
        format="onnx",
        imgsz=DEFAULT_IMGSZ,
        opset=OPSET,
        simplify=True,
        dynamic=False,
        half=False,
    )
    exported_onnx = Path(export_path)

    # Copy to MAUI assets (overwrites the old model)
    MAUI_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    maui_dest = MAUI_ASSETS_DIR / "detector.onnx"
    shutil.copy2(exported_onnx, maui_dest)

    # Also keep a copy in models/
    shutil.copy2(exported_onnx, MODELS_DIR / "detector.onnx")

    print(f"ONNX exported  : {exported_onnx}")
    print(f"Copied to MAUI : {maui_dest}")


def print_final_instructions(finetuned_pt: Path):
    print(
        f"\nFine-tuning complete.\n"
        f"  Fine-tuned model : {finetuned_pt}\n"
        f"  ONNX exported to : {MAUI_ASSETS_DIR / 'detector.onnx'}\n"
        f"\n"
        f"To use the new model in the app:\n"
        f"  1. Rebuild and redeploy:\n"
        f"       cd mobile_app\n"
        f"       dotnet build -t:Run -f net10.0-android -c Debug "
        f"-p:RuntimeIdentifier=android-arm64\n"
        f"  2. Test on a fresh phone photo to verify improvement.\n"
        f"  3. If accuracy is still insufficient, collect more images\n"
        f"     and re-run auto_label.py → retrain_detector.py.\n"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune best.pt on phone images and export to ONNX."
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to data.yaml (generated by auto_label.py)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Fine-tuning epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Input image size (default: {DEFAULT_IMGSZ})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Batch size (default: {DEFAULT_BATCH}, lower to 4 if GPU OOM)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=DEFAULT_NAME,
        help=f"Run name in training_logs/ (default: {DEFAULT_NAME})",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=DEFAULT_FREEZE,
        help=f"Freeze first N backbone layers (default: {DEFAULT_FREEZE}, use 0 for full fine-tune)",
    )
    args = parser.parse_args()

    print(f"Detector   : {DETECTOR_PT}")
    print(f"data.yaml  : {args.data}")
    print()

    print("Step 1/3 — Checking prerequisites…")
    cfg, dataset_root = check_prerequisites(args.data)

    print("Step 2/3 — Splitting train/val if needed…")
    split_train_val(args.data)

    print("Step 3/3 — Fine-tuning…")
    best_pt = run_fine_tuning(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        run_name=args.name,
        freeze=args.freeze,
    )

    save_and_export(best_pt)
    print_final_instructions(MODELS_DIR / "detector_finetuned.pt")


if __name__ == "__main__":
    main()
