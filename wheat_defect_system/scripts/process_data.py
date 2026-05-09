"""
Wheat Defect Data Processing Pipeline
- Converts HEIC images to JPG
- Extracts frames from MOV videos
- Runs YOLOv8 detector to crop individual seeds
- Organizes crops by source folder label (broken/whole)

Run from wheat_defect_system folder:
    python scripts/process_data.py
"""

import os
import sys
from pathlib import Path
import cv2

# Add parent directory to path for imports
SYSTEM_DIR = Path(__file__).parent.parent
ROOT_DIR = SYSTEM_DIR.parent

sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO

# Try to import HEIC support
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORT = True
except ImportError:
    HEIC_SUPPORT = False
    print("WARNING: pillow-heif not installed. Run: pip install pillow-heif")

from PIL import Image

# Configuration - paths relative to wheat_defect_system
DATA_DIR = SYSTEM_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CROPS_DIR = DATA_DIR / "crops"
DETECTOR_PATH = ROOT_DIR / "best.pt"

# Processing settings
VIDEO_FRAME_INTERVAL = 30  # Extract every 30th frame (~1 per second for 30fps video)
DETECTION_CONF = 0.25      # Confidence threshold for detection
CROP_PADDING = 5           # Pixels to add around bounding box


def convert_heic_to_jpg(heic_path: Path, output_path: Path) -> bool:
    """Convert HEIC image to JPG format."""
    if not HEIC_SUPPORT:
        print(f"  Skipping {heic_path.name} - HEIC support not available")
        return False

    try:
        img = Image.open(heic_path)
        img = img.convert("RGB")
        img.save(output_path, "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"  Error converting {heic_path.name}: {e}")
        return False


def extract_video_frames(video_path: Path, output_dir: Path, interval: int = 30) -> list:
    """Extract frames from video at specified interval."""
    frames = []
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"  Error opening video: {video_path.name}")
        return frames

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % interval == 0:
            frame_path = output_dir / f"{video_path.stem}_frame{saved_count:04d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frames.append(frame_path)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"  Extracted {saved_count} frames from {video_path.name}")
    return frames


def crop_seeds_from_image(model: YOLO, image_path: Path, output_dir: Path, label: str) -> int:
    """Run detection and crop individual seeds from image."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  Error reading image: {image_path.name}")
        return 0

    h, w = img.shape[:2]
    results = model.predict(source=img, conf=DETECTION_CONF, verbose=False)

    crop_count = 0
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for i, box in enumerate(boxes.xyxy):
            x1, y1, x2, y2 = map(int, box.tolist())

            # Add padding
            x1 = max(0, x1 - CROP_PADDING)
            y1 = max(0, y1 - CROP_PADDING)
            x2 = min(w, x2 + CROP_PADDING)
            y2 = min(h, y2 + CROP_PADDING)

            # Crop and save
            crop = img[y1:y2, x1:x2]
            crop_filename = f"{image_path.stem}_seed{crop_count:03d}.jpg"
            crop_path = output_dir / label / crop_filename
            cv2.imwrite(str(crop_path), crop)
            crop_count += 1

    return crop_count


def process_folder(model: YOLO, input_folder: Path, temp_dir: Path, output_dir: Path, label: str):
    """Process all images and videos in a folder."""
    print(f"\nProcessing '{label}' folder...")

    # Create directories
    temp_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / label).mkdir(parents=True, exist_ok=True)

    heic_files = list(input_folder.glob("*.HEIC")) + list(input_folder.glob("*.heic"))
    video_files = list(input_folder.glob("*.MOV")) + list(input_folder.glob("*.mov")) + \
                  list(input_folder.glob("*.mp4")) + list(input_folder.glob("*.MP4"))
    jpg_files = list(input_folder.glob("*.jpg")) + list(input_folder.glob("*.JPG")) + \
                list(input_folder.glob("*.jpeg")) + list(input_folder.glob("*.JPEG")) + \
                list(input_folder.glob("*.png")) + list(input_folder.glob("*.PNG"))

    all_images = []

    # Convert HEIC files
    if heic_files:
        print(f"  Converting {len(heic_files)} HEIC files...")
        for heic_file in heic_files:
            jpg_path = temp_dir / f"{heic_file.stem}.jpg"
            if convert_heic_to_jpg(heic_file, jpg_path):
                all_images.append(jpg_path)

    # Extract video frames
    if video_files:
        print(f"  Extracting frames from {len(video_files)} videos...")
        for video_file in video_files:
            frames = extract_video_frames(video_file, temp_dir, VIDEO_FRAME_INTERVAL)
            all_images.extend(frames)

    # Add existing JPG/PNG files
    all_images.extend(jpg_files)

    # Process all images through detector
    print(f"  Running detection on {len(all_images)} images...")
    total_crops = 0
    for img_path in all_images:
        crops = crop_seeds_from_image(model, img_path, output_dir, label)
        total_crops += crops

    print(f"  Created {total_crops} seed crops for '{label}'")
    return total_crops


def main():
    print("=" * 50)
    print("Wheat Defect Data Processing Pipeline")
    print("=" * 50)

    # Check HEIC support
    if not HEIC_SUPPORT:
        print("\nERROR: pillow-heif is required for HEIC conversion.")
        print("Please run: pip install pillow-heif")
        return

    # Load model
    print(f"\nLoading model: {DETECTOR_PATH}")
    if not DETECTOR_PATH.exists():
        print(f"ERROR: Model not found at {DETECTOR_PATH}")
        return

    model = YOLO(str(DETECTOR_PATH))

    # Process each folder
    total_broken = 0
    total_whole = 0

    broken_dir = RAW_DIR / "broken"
    if broken_dir.exists():
        total_broken = process_folder(
            model, broken_dir,
            PROCESSED_DIR / "broken",
            CROPS_DIR, "broken"
        )
    else:
        print(f"WARNING: Broken folder not found at {broken_dir}")

    whole_dir = RAW_DIR / "whole"
    if whole_dir.exists():
        total_whole = process_folder(
            model, whole_dir,
            PROCESSED_DIR / "whole",
            CROPS_DIR, "whole"
        )
    else:
        print(f"WARNING: Whole folder not found at {whole_dir}")

    # Summary
    print("\n" + "=" * 50)
    print("PROCESSING COMPLETE")
    print("=" * 50)
    print(f"Broken seed crops: {total_broken}")
    print(f"Whole seed crops:  {total_whole}")
    print(f"Total crops:       {total_broken + total_whole}")
    print(f"\nOutput saved to: {CROPS_DIR}")
    print("\nNext step: Run train_classifier.py")


if __name__ == "__main__":
    main()
