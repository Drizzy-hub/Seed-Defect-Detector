"""
Android Data Processing Script
- Processes Android/Broken/ and Android/Whole/ JPGs → adds crops to existing crops/broken & crops/whole
- Processes Android/Mixed/ JPGs → saves crops to crops/android_mixed_review/ for manual sorting

After running this script:
  1. Open data/crops/android_mixed_review/ and sort each crop into:
       data/crops/broken/   or   data/crops/whole/
  2. Run train_classifier.py to retrain with all data combined.

Run from wheat_defect_system folder:
    python scripts/process_android_data.py
"""

import sys
from pathlib import Path
import cv2

SYSTEM_DIR = Path(__file__).parent.parent
ROOT_DIR = SYSTEM_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO

DATA_DIR    = SYSTEM_DIR / "data"
ANDROID_DIR = DATA_DIR / "raw" / "Android"
CROPS_DIR   = DATA_DIR / "crops"
REVIEW_DIR  = CROPS_DIR / "android_mixed_review"
DETECTOR_PATH = ROOT_DIR / "best.pt"

DETECTION_CONF = 0.15   # Same threshold as the app
CROP_PADDING   = 5


def crop_seeds(model: YOLO, image_path: Path, output_dir: Path, prefix: str) -> int:
    """Detect seeds in image and save individual crops to output_dir."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  Could not read: {image_path.name}")
        return 0

    h, w = img.shape[:2]
    results = model.predict(source=img, conf=DETECTION_CONF, verbose=False)

    count = 0
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box.tolist())
            x1 = max(0, x1 - CROP_PADDING)
            y1 = max(0, y1 - CROP_PADDING)
            x2 = min(w, x2 + CROP_PADDING)
            y2 = min(h, y2 + CROP_PADDING)

            crop = img[y1:y2, x1:x2]
            out_path = output_dir / f"{prefix}_{image_path.stem}_seed{count:03d}.jpg"
            cv2.imwrite(str(out_path), crop)
            count += 1

    return count


def process_labeled_folder(model: YOLO, source_dir: Path, label: str) -> int:
    """Process a folder where all images share one label (Broken or Whole)."""
    out_dir = CROPS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    seen = set()
    jpgs = []
    for p in source_dir.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg") and p.name.lower() not in seen:
            seen.add(p.name.lower())
            jpgs.append(p)

    if not jpgs:
        print(f"  No JPG files found in {source_dir}")
        return 0

    print(f"  {len(jpgs)} images → crops/{label}/")
    total = 0
    for img_path in jpgs:
        n = crop_seeds(model, img_path, out_dir, f"android_{label}")
        print(f"    {img_path.name}: {n} crops")
        total += n

    print(f"  Total: {total} crops added to crops/{label}/")
    return total


def process_mixed_folder(model: YOLO, source_dir: Path) -> int:
    """Process Mixed folder — crops saved to review dir for manual sorting."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    seen = set()
    jpgs = []
    for p in source_dir.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg") and p.name.lower() not in seen:
            seen.add(p.name.lower())
            jpgs.append(p)

    if not jpgs:
        print(f"  No JPG files found in {source_dir}")
        return 0

    print(f"  {len(jpgs)} images → crops/android_mixed_review/  (needs manual sorting)")
    total = 0
    for img_path in jpgs:
        n = crop_seeds(model, img_path, REVIEW_DIR, "android_mixed")
        print(f"    {img_path.name}: {n} crops")
        total += n

    print(f"  Total: {total} crops need manual sorting")
    return total


def main():
    print("=" * 55)
    print("Android Data Processing")
    print("=" * 55)

    if not DETECTOR_PATH.exists():
        print(f"ERROR: Detector not found at {DETECTOR_PATH}")
        return

    if not ANDROID_DIR.exists():
        print(f"ERROR: Android folder not found at {ANDROID_DIR}")
        return

    model = YOLO(str(DETECTOR_PATH))

    broken_total = 0
    whole_total  = 0
    mixed_total  = 0

    broken_src = ANDROID_DIR / "Broken"
    if broken_src.exists():
        print(f"\nProcessing Android/Broken/")
        broken_total = process_labeled_folder(model, broken_src, "broken")
    else:
        print(f"WARNING: {broken_src} not found — skipping")

    whole_src = ANDROID_DIR / "Whole"
    if whole_src.exists():
        print(f"\nProcessing Android/Whole/")
        whole_total = process_labeled_folder(model, whole_src, "whole")
    else:
        print(f"WARNING: {whole_src} not found — skipping")

    mixed_src = ANDROID_DIR / "Mixed"
    if mixed_src.exists():
        print(f"\nProcessing Android/Mixed/")
        mixed_total = process_mixed_folder(model, mixed_src)
    else:
        print(f"WARNING: {mixed_src} not found — skipping")

    print("\n" + "=" * 55)
    print("DONE")
    print("=" * 55)
    print(f"  Added to crops/broken/ : {broken_total} crops")
    print(f"  Added to crops/whole/  : {whole_total} crops")
    print(f"  Needs manual sorting   : {mixed_total} crops")

    if mixed_total > 0:
        print(f"\nNext — sort mixed crops:")
        print(f"  Open:  {REVIEW_DIR}")
        print(f"  Move each crop to:")
        print(f"    {CROPS_DIR / 'broken'}")
        print(f"    {CROPS_DIR / 'whole'}")

    print(f"\nThen retrain:")
    print(f"  python scripts/train_classifier.py")


if __name__ == "__main__":
    main()
