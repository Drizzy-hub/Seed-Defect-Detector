"""
extract_crops.py — Extract labelled seed crops from phone photos
================================================================
USAGE:
    python wheat_defect_system/scripts/extract_crops.py \\
        --broken path/to/broken_seed_photos/ \\
        --whole  path/to/whole_seed_photos/ \\
        --output wheat_defect_system/data/phone_crops/

    Then run retrain_classifier.py --crops wheat_defect_system/data/phone_crops/

HOW TO COLLECT PHONE PHOTOS:
    The easiest method is to photograph separate trays:
        1. Fill a tray with only BROKEN seeds, photograph it, tap 💾 in the app
        2. Fill a tray with only WHOLE seeds, photograph it, tap 💾 in the app
        3. Transfer photos from Pictures/SeedTraining/ on the phone to PC
        4. Put broken-tray photos in one folder, whole-tray photos in another
        5. Run this script

    Aim for 5–10 photos per class (each photo will yield ~15–30 crops).
    More variety (different lighting, distances) = better generalisation.

WHAT IT DOES:
    1. Runs the detector (best.pt) on each photo at conf=0.15
    2. Crops each detected seed (+ 5px padding) and saves as JPEG
    3. Writes all broken-source crops → output/broken/
               all whole-source  crops → output/whole/
    4. Prints a summary with crop counts

REQUIREMENTS:
    pip install ultralytics opencv-python
    venv\\Scripts\\activate
"""

import argparse
from pathlib import Path

import cv2

# ── Path constants ────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
SYSTEM_DIR   = SCRIPT_DIR.parent
ROOT_DIR     = SYSTEM_DIR.parent

DETECTOR_PT  = ROOT_DIR / "best.pt"

CONF_THRESH  = 0.15
IOU_THRESH   = 0.50
CROP_PADDING = 5
IMG_EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".heic"}


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_from_folder(detector, photos_dir: Path, out_dir: Path, label: str) -> int:
    """Run detector on every image in photos_dir and save crops to out_dir/label/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [p for p in photos_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    if not images:
        print(f"  No images found in {photos_dir}")
        return 0

    total_crops = 0
    for img_path in sorted(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  Skipping unreadable file: {img_path.name}")
            continue

        h, w = img.shape[:2]
        results = detector.predict(
            source=img, conf=CONF_THRESH, iou=IOU_THRESH,
            classes=[3],    # wheat class only
            verbose=False,
        )

        crop_count = 0
        for result in results:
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
                crop = img[y1:y2, x1:x2]
                dest = out_dir / f"{img_path.stem}_crop{crop_count:04d}.jpg"
                cv2.imwrite(str(dest), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crop_count += 1

        print(f"  {img_path.name}: {crop_count} crops")
        total_crops += crop_count

    return total_crops


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract labelled seed crops from phone photos for classifier retraining."
    )
    parser.add_argument("--broken", type=Path, required=True,
                        help="Folder of phone photos showing BROKEN seeds")
    parser.add_argument("--whole",  type=Path, required=True,
                        help="Folder of phone photos showing WHOLE seeds")
    parser.add_argument("--output", type=Path,
                        default=SYSTEM_DIR / "data" / "phone_crops",
                        help="Output directory (default: data/phone_crops/)")
    args = parser.parse_args()

    if not DETECTOR_PT.exists():
        raise FileNotFoundError(
            f"Detector not found: {DETECTOR_PT}\n"
            "Run from the project root directory."
        )

    from ultralytics import YOLO
    print(f"Loading detector: {DETECTOR_PT.name}")
    detector = YOLO(str(DETECTOR_PT))

    print(f"\nExtracting BROKEN crops from: {args.broken}")
    n_broken = extract_from_folder(detector, args.broken, args.output, "broken")

    print(f"\nExtracting WHOLE crops from: {args.whole}")
    n_whole = extract_from_folder(detector, args.whole, args.output, "whole")

    print(f"\n{'─'*50}")
    print(f"Extraction complete:")
    print(f"  Broken crops : {n_broken}  →  {args.output / 'broken'}")
    print(f"  Whole crops  : {n_whole}   →  {args.output / 'whole'}")
    print(f"\nNext step:")
    print(f"  python wheat_defect_system/scripts/retrain_classifier.py \\")
    print(f"      --crops {args.output} --mix")


if __name__ == "__main__":
    main()
