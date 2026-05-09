"""
Wheat Defect Detection - Combined Inference Script
Runs both Stage 1 (detection) and Stage 2 (classification) on input images.

Run from wheat_defect_system folder:
    python scripts/run_inference.py --source image.jpg
    python scripts/run_inference.py --source folder/
    python scripts/run_inference.py --source video.mp4
"""

import argparse
import os
import sys
from pathlib import Path
import cv2
import numpy as np

# Add parent directory to path for imports
SYSTEM_DIR = Path(__file__).parent.parent
ROOT_DIR = SYSTEM_DIR.parent

sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO

# Configuration - paths relative to wheat_defect_system
DETECTOR_PATH = ROOT_DIR / "best.pt"
CLASSIFIER_PATH = SYSTEM_DIR / "models" / "wheat_classifier.pt"
RESULTS_DIR = SYSTEM_DIR / "results"

# Detection settings
DETECTION_CONF = 0.15      # Confidence threshold for detection (lowered to catch more seeds)
DETECTION_IOU = 0.5        # IoU threshold for NMS (higher = allows more overlapping boxes)
CLASSIFICATION_CONF = 0.5  # Confidence threshold for classification
CROP_PADDING = 5           # Pixels to add around bounding box

# Colors (BGR format for OpenCV)
COLORS = {
    "whole": (0, 255, 0),    # Green
    "broken": (0, 0, 255),   # Red
    "unknown": (128, 128, 128)  # Gray
}


class WheatDefectDetector:
    """Combined detector and classifier for wheat seed defects."""

    def __init__(self, detector_path: Path, classifier_path: Path):
        """Initialize both models."""
        print("Loading models...")
        print(f"  Detector: {detector_path}")
        print(f"  Classifier: {classifier_path}")

        self.detector = YOLO(str(detector_path))
        self.classifier = YOLO(str(classifier_path))

        # Get class names from classifier
        self.class_names = self.classifier.names
        print(f"  Classes: {self.class_names}")
        print("Models loaded successfully.\n")

    def process_image(self, image_path: Path, save_output: bool = True) -> dict:
        """
        Process a single image through both stages.

        Returns:
            dict with counts and results
        """
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Error: Could not read image {image_path}")
            return None

        return self.process_frame(img, image_path.stem, save_output)

    def process_frame(self, img: np.ndarray, name: str = "frame", save_output: bool = True) -> dict:
        """
        Process a single frame/image through both stages.

        Args:
            img: OpenCV image (BGR)
            name: Name for saving output
            save_output: Whether to save the annotated image

        Returns:
            dict with counts and results
        """
        h, w = img.shape[:2]
        annotated_img = img.copy()

        # Stage 1: Detection
        detections = self.detector.predict(source=img, conf=DETECTION_CONF, iou=DETECTION_IOU, verbose=False)

        # Track results
        results = {
            "whole": 0,
            "broken": 0,
            "total": 0,
            "details": []
        }

        # Process each detection
        for result in detections:
            boxes = result.boxes
            if boxes is None:
                continue

            for i, box in enumerate(boxes.xyxy):
                x1, y1, x2, y2 = map(int, box.tolist())

                # Add padding for crop
                crop_x1 = max(0, x1 - CROP_PADDING)
                crop_y1 = max(0, y1 - CROP_PADDING)
                crop_x2 = min(w, x2 + CROP_PADDING)
                crop_y2 = min(h, y2 + CROP_PADDING)

                # Crop the seed
                crop = img[crop_y1:crop_y2, crop_x1:crop_x2]

                # Stage 2: Classification
                cls_result = self.classifier.predict(source=crop, verbose=False)

                # Get prediction
                if cls_result and len(cls_result) > 0:
                    probs = cls_result[0].probs
                    class_id = probs.top1
                    confidence = probs.top1conf.item()
                    class_name = self.class_names[class_id]
                else:
                    class_name = "unknown"
                    confidence = 0.0

                # Update counts
                if class_name in results:
                    results[class_name] += 1
                results["total"] += 1

                # Store details
                results["details"].append({
                    "box": (x1, y1, x2, y2),
                    "class": class_name,
                    "confidence": confidence
                })

                # Draw on image
                color = COLORS.get(class_name, COLORS["unknown"])

                # Draw bounding box
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

                # Draw label background
                label = f"{class_name} {confidence:.0%}"
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    annotated_img,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w + 5, y1),
                    color,
                    -1
                )

                # Draw label text
                cv2.putText(
                    annotated_img,
                    label,
                    (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

        # Draw summary on image
        self._draw_summary(annotated_img, results)

        # Save output
        if save_output:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            output_path = RESULTS_DIR / f"{name}_result.jpg"
            cv2.imwrite(str(output_path), annotated_img)
            print(f"  Saved: {output_path}")

        return results, annotated_img

    def _draw_summary(self, img: np.ndarray, results: dict):
        """Draw summary statistics on the image."""
        h, w = img.shape[:2]

        # Summary box dimensions
        box_w, box_h = 200, 100
        margin = 10

        # Draw semi-transparent background
        overlay = img.copy()
        cv2.rectangle(
            overlay,
            (w - box_w - margin, margin),
            (w - margin, box_h + margin),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

        # Draw text
        x_text = w - box_w
        y_text = 35

        cv2.putText(img, "SUMMARY", (x_text, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_text += 25
        cv2.putText(img, f"Total: {results['total']}", (x_text, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        y_text += 20
        cv2.putText(img, f"Whole: {results['whole']}", (x_text, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["whole"], 1)

        y_text += 20
        cv2.putText(img, f"Broken: {results['broken']}", (x_text, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["broken"], 1)

    def process_video(self, video_path: Path, save_output: bool = True) -> dict:
        """Process a video file."""
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return None

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Processing video: {video_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")

        # Setup output video
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = RESULTS_DIR / f"{video_path.stem}_result.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        frame_count = 0
        total_results = {"whole": 0, "broken": 0, "total": 0, "frames": 0}

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Process frame
            results, annotated_frame = self.process_frame(
                frame, f"frame_{frame_count}", save_output=False
            )

            # Write to output video
            out.write(annotated_frame)

            # Accumulate results
            total_results["whole"] += results["whole"]
            total_results["broken"] += results["broken"]
            total_results["total"] += results["total"]
            total_results["frames"] += 1

            # Progress update
            if frame_count % 30 == 0:
                print(f"  Processed {frame_count}/{total_frames} frames...")

        cap.release()
        out.release()

        print(f"\nVideo processing complete!")
        print(f"  Output saved: {output_path}")

        return total_results

    def process_folder(self, folder_path: Path) -> dict:
        """Process all images in a folder."""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.heic'}
        images = [f for f in folder_path.iterdir()
                  if f.suffix.lower() in image_extensions]

        if not images:
            print(f"No images found in {folder_path}")
            return None

        print(f"Found {len(images)} images in {folder_path}\n")

        all_results = {"whole": 0, "broken": 0, "total": 0, "images": 0}

        for img_path in images:
            print(f"Processing: {img_path.name}")
            results, _ = self.process_image(img_path)

            if results:
                all_results["whole"] += results["whole"]
                all_results["broken"] += results["broken"]
                all_results["total"] += results["total"]
                all_results["images"] += 1

        return all_results


def print_results(results: dict, source_type: str = "image"):
    """Print formatted results."""
    print("\n" + "=" * 50)
    print("DETECTION RESULTS")
    print("=" * 50)

    if source_type == "folder":
        print(f"Images processed: {results.get('images', 0)}")
    elif source_type == "video":
        print(f"Frames processed: {results.get('frames', 0)}")

    print(f"\nTotal seeds detected: {results['total']}")
    print(f"  Whole (healthy):    {results['whole']} ({results['whole']/max(results['total'],1)*100:.1f}%)")
    print(f"  Broken (defective): {results['broken']} ({results['broken']/max(results['total'],1)*100:.1f}%)")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Wheat Defect Detection - Two-Stage Inference"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to image, video, or folder"
    )
    parser.add_argument(
        "--detector",
        type=str,
        default=str(DETECTOR_PATH),
        help="Path to detector model"
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default=str(CLASSIFIER_PATH),
        help="Path to classifier model"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save output images/videos"
    )

    args = parser.parse_args()

    source_path = Path(args.source)

    if not source_path.exists():
        print(f"Error: Source not found: {source_path}")
        return

    # Initialize detector
    detector = WheatDefectDetector(
        Path(args.detector),
        Path(args.classifier)
    )

    save_output = not args.no_save

    # Process based on source type
    if source_path.is_dir():
        results = detector.process_folder(source_path)
        if results:
            print_results(results, "folder")

    elif source_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        results = detector.process_video(source_path, save_output)
        if results:
            print_results(results, "video")

    else:
        print(f"Processing: {source_path.name}")
        results, _ = detector.process_image(source_path, save_output)
        if results:
            print_results(results, "image")

    print(f"\nOutput saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
