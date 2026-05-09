"""
extract_mixed_crops.py — Auto-label seed crops from mixed images
================================================================
Use this when photos contain BOTH broken and whole seeds in the same frame
(e.g. Lightning_mixed captured under various lighting conditions).

USAGE:
    python wheat_defect_system/scripts/extract_mixed_crops.py \\
        --input  wheat_defect_system/data/raw/Lightning_mixed/ \\
        --output wheat_defect_system/data/lightning_crops/

    Then retrain the classifier mixing in the new crops:
        python wheat_defect_system/scripts/retrain_classifier.py \\
            --crops wheat_defect_system/data/lightning_crops/ --mix

HOW IT WORKS:
    1. Runs best.pt detector (conf=0.15, iou=0.5) on every image
    2. Crops each detected wheat seed (+ 5px padding)
    3. Runs wheat_classifier.pt on each crop — predicts broken vs whole
    4. Saves crops to output/broken/ or output/whole/ if confidence >= threshold
    5. Saves low-confidence crops to output/uncertain/ for manual review

OPTIONS:
    --conf-cls   Min classifier confidence to auto-label (default: 0.85)
                 Crops below this go to output/uncertain/

REQUIREMENTS:
    pip install ultralytics opencv-python
    Activate the project venv first: venv\\Scripts\\activate
"""

import argparse
from pathlib import Path

import cv2

# ── Path constants ────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
SYSTEM_DIR    = SCRIPT_DIR.parent
ROOT_DIR      = SYSTEM_DIR.parent

DETECTOR_PT   = ROOT_DIR / "best.pt"
CLASSIFIER_PT = SYSTEM_DIR / "models" / "wheat_classifier.pt"

# ── Constants ─────────────────────────────────────────────────────────────────
DET_CONF         = 0.15
DET_IOU          = 0.50
WHEAT_CLASS      = 3       # best.pt: 0=Paddy 1=Peas 2=Soybean 3=Wheat
CROP_PADDING     = 5
IMG_EXTS         = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES          = ["broken", "whole"]   # alphabetical — matches classifier output
DEFAULT_CLS_CONF = 0.85


# ── Core ──────────────────────────────────────────────────────────────────────

def process_images(detector, classifier, images: list,
                   output_dir: Path, cls_conf_thresh: float) -> dict:
    counts = {"broken": 0, "whole": 0, "uncertain": 0, "skipped": 0}

    for folder in ("broken", "whole", "uncertain"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(images, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  [{idx:3d}/{len(images)}] {img_path.name}: unreadable — skipped")
            counts["skipped"] += 1
            continue

        h, w = img_bgr.shape[:2]

        det_results = detector.predict(
            source=img_bgr,
            conf=DET_CONF,
            iou=DET_IOU,
            classes=[WHEAT_CLASS],
            verbose=False,
        )

        n_broken = n_whole = n_unc = crop_idx = 0

        for result in det_results:
            if result.boxes is None:
                continue
            for box in result.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box.tolist())
                x1 = max(0, x1 - CROP_PADDING)
                y1 = max(0, y1 - CROP_PADDING)
                x2 = min(w, x2 + CROP_PADDING)
                y2 = min(h, y2 + CROP_PADDING)
                if (x2 - x1) < 5 or (y2 - y1) < 5:
                    continue

                crop = img_bgr[y1:y2, x1:x2]

                cls_result = classifier.predict(source=crop, verbose=False)
                probs     = cls_result[0].probs
                pred_idx  = int(probs.top1)
                pred_conf = float(probs.top1conf)
                label     = CLASSES[pred_idx]

                if pred_conf >= cls_conf_thresh:
                    dest = output_dir / label
                    if label == "broken":
                        n_broken += 1
                    else:
                        n_whole += 1
                else:
                    dest  = output_dir / "uncertain"
                    label = "uncertain"
                    n_unc += 1

                fname = f"{img_path.stem}_c{crop_idx:04d}_{label}_{pred_conf:.2f}.jpg"
                cv2.imwrite(str(dest / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crop_idx += 1

        counts["broken"]    += n_broken
        counts["whole"]     += n_whole
        counts["uncertain"] += n_unc

        total = n_broken + n_whole + n_unc
        print(f"  [{idx:3d}/{len(images)}] {img_path.name}: "
              f"{n_broken}B  {n_whole}W  {n_unc}?  ({total} seeds)")

    return counts


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Detect and auto-label seed crops from mixed images."
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="Folder of images with mixed broken and whole seeds")
    parser.add_argument("--output", type=Path,
                        default=SYSTEM_DIR / "data" / "mixed_crops",
                        help="Output folder (default: data/mixed_crops/)")
    parser.add_argument("--conf-cls", type=float, default=DEFAULT_CLS_CONF,
                        metavar="THRESH",
                        help=f"Min classifier confidence to keep a label "
                             f"(default: {DEFAULT_CLS_CONF}). "
                             "Crops below this go to output/uncertain/")
    args = parser.parse_args()

    for path, name in [(DETECTOR_PT, "Detector"), (CLASSIFIER_PT, "Classifier")]:
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")
    if not args.input.exists():
        raise FileNotFoundError(f"Input folder not found: {args.input}")

    images = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise ValueError(f"No images found in {args.input}")

    print(f"Detector   : {DETECTOR_PT.name}")
    print(f"Classifier : {CLASSIFIER_PT.name}")
    print(f"Input      : {args.input}  ({len(images)} images)")
    print(f"Output     : {args.output}")
    print(f"Cls conf>= : {args.conf_cls}")
    print()

    from ultralytics import YOLO
    print("Loading detector…")
    detector   = YOLO(str(DETECTOR_PT))
    print("Loading classifier…")
    classifier = YOLO(str(CLASSIFIER_PT))
    print()

    counts = process_images(detector, classifier, images, args.output, args.conf_cls)

    total = counts["broken"] + counts["whole"] + counts["uncertain"]
    print(f"\n{'─'*55}")
    print(f"Done — {total} seeds from {len(images)} images")
    print(f"  Broken    : {counts['broken']:>5}  →  {args.output / 'broken'}")
    print(f"  Whole     : {counts['whole']:>5}  →  {args.output / 'whole'}")
    if counts["uncertain"]:
        print(f"  Uncertain : {counts['uncertain']:>5}  →  {args.output / 'uncertain'}")
        print(f"  ^ Review these and move to broken/ or whole/ before retraining.")
    if counts["skipped"]:
        print(f"  Skipped   : {counts['skipped']} unreadable images")

    print(f"\nNext — retrain the classifier (blends with original lab data):")
    print(f"  python wheat_defect_system/scripts/retrain_classifier.py \\")
    print(f"      --crops {args.output} --mix")


if __name__ == "__main__":
    main()
