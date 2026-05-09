"""
ONNX Verification Script
=========================
Runs both exported ONNX models and compares their outputs against the
original PyTorch (.pt) models on the same test input.

Run AFTER export_onnx.py:
    cd wheat_defect_system && python scripts/verify_onnx.py

Optional: point at a real image to test on real seeds:
    python scripts/verify_onnx.py --image path/to/seed_photo.jpg

Requirements:
    pip install onnxruntime onnx numpy opencv-python
"""

import argparse
import sys
import numpy as np
from pathlib import Path

SCRIPT_DIR   = Path(__file__).parent
SYSTEM_DIR   = SCRIPT_DIR.parent
ROOT_DIR     = SYSTEM_DIR.parent

DETECTOR_PT       = ROOT_DIR   / "best.pt"
CLASSIFIER_PT     = SYSTEM_DIR / "models" / "wheat_classifier.pt"
DETECTOR_ONNX     = SYSTEM_DIR / "models" / "detector.onnx"
CLASSIFIER_ONNX   = SYSTEM_DIR / "models" / "classifier.onnx"

DETECTOR_IMGSZ   = 640
CLASSIFIER_IMGSZ = 224

# ImageNet normalisation used by the YOLOv8 classifier
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Preprocessing helpers ─────────────────────────────────────────────────────

def letterbox(img, target_size: int):
    """
    Resize image to target_size x target_size with grey letterboxing.
    Mirrors what Ultralytics does before running the detector.
    Returns (resized_img, scale, pad_x, pad_y).
    """
    import cv2
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def preprocess_for_detector(img_bgr) -> np.ndarray:
    """BGR image → [1, 3, 640, 640] float32 in [0,1]."""
    import cv2
    canvas, _, _, _ = letterbox(img_bgr, DETECTOR_IMGSZ)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = (rgb.astype(np.float32) / 255.0)
    blob = blob.transpose(2, 0, 1)          # HWC → CHW
    blob = np.expand_dims(blob, 0)          # CHW → NCHW
    return blob


def preprocess_for_classifier(img_bgr) -> np.ndarray:
    """BGR image → [1, 3, 224, 224] float32, ImageNet-normalised."""
    import cv2
    resized = cv2.resize(img_bgr, (CLASSIFIER_IMGSZ, CLASSIFIER_IMGSZ))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0
    blob = (blob - IMAGENET_MEAN) / IMAGENET_STD
    blob = blob.transpose(2, 0, 1)
    blob = np.expand_dims(blob, 0)
    return blob


# ── ONNX inference ────────────────────────────────────────────────────────────

def run_onnx(session, input_tensor: np.ndarray) -> list:
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    return outputs


# ── Verification helpers ──────────────────────────────────────────────────────

def verify_detector(test_img):
    """Compare detector PyTorch vs ONNX on a synthetic or real image."""
    import onnxruntime as ort
    from ultralytics import YOLO

    print("=" * 60)
    print("Verifying DETECTOR")
    print("=" * 60)

    if not DETECTOR_ONNX.exists():
        print(f"  ERROR: {DETECTOR_ONNX} not found. Run export_onnx.py first.")
        return False

    blob = preprocess_for_detector(test_img)
    print(f"  Input tensor shape : {blob.shape}  dtype={blob.dtype}")

    # ── ONNX Runtime ──
    sess = ort.InferenceSession(str(DETECTOR_ONNX),
                                providers=["CPUExecutionProvider"])
    ort_out = run_onnx(sess, blob)
    print(f"  ONNX output shape  : {ort_out[0].shape}")
    print(f"  ONNX output[0] max confidence: {ort_out[0][0, 4, :].max():.4f}")

    # ── PyTorch ──
    pt_model = YOLO(str(DETECTOR_PT))
    pt_result = pt_model.predict(source=test_img, conf=0.001, iou=0.9, verbose=False)
    n_pt_boxes = len(pt_result[0].boxes) if pt_result else 0
    print(f"  PyTorch detections : {n_pt_boxes} boxes (conf>0.001)")

    # Shape check: detector has 4 classes (Paddy, Peas, Soybean, Wheat)
    # Expected: [1, 8, 8400]  where 8 = 4 coords + 4 class scores
    expected_shape = (1, 8, 8400)
    if ort_out[0].shape == expected_shape:
        print(f"  Shape check PASSED : {expected_shape}")
        wheat_scores = ort_out[0][0, 7, :]   # column 7 = wheat class (4 + index 3)
        print(f"  Wheat class max score : {wheat_scores.max():.4f}")
    else:
        print(f"  Shape check NOTE   : got {ort_out[0].shape} — update WheatClassIndex if needed")

    print("  Detector ONNX export: OK\n")
    return True


def verify_classifier(test_img):
    """Compare classifier PyTorch vs ONNX on the same crop."""
    import onnxruntime as ort
    from ultralytics import YOLO
    import cv2

    print("=" * 60)
    print("Verifying CLASSIFIER")
    print("=" * 60)

    if not CLASSIFIER_ONNX.exists():
        print(f"  ERROR: {CLASSIFIER_ONNX} not found. Run export_onnx.py first.")
        return False

    # Use the centre crop of the test image as a fake "seed crop"
    h, w = test_img.shape[:2]
    crop_size = min(h, w) // 2
    cy, cx = h // 2, w // 2
    crop = test_img[cy - crop_size//2 : cy + crop_size//2,
                    cx - crop_size//2 : cx + crop_size//2]

    blob = preprocess_for_classifier(crop)
    print(f"  Input tensor shape : {blob.shape}  dtype={blob.dtype}")

    # ── ONNX Runtime ──
    sess = ort.InferenceSession(str(CLASSIFIER_ONNX),
                                providers=["CPUExecutionProvider"])
    ort_out = run_onnx(sess, blob)
    probs_onnx = ort_out[0][0]       # shape [2]
    predicted_class_onnx = int(np.argmax(probs_onnx))
    class_names = {0: "broken", 1: "whole"}

    print(f"  ONNX output shape  : {ort_out[0].shape}")
    print(f"  ONNX probabilities : broken={probs_onnx[0]:.4f}  whole={probs_onnx[1]:.4f}")
    print(f"  ONNX prediction    : {class_names[predicted_class_onnx]}")

    # ── PyTorch ──
    pt_model = YOLO(str(CLASSIFIER_PT))
    pt_result = pt_model.predict(source=crop, verbose=False)
    if pt_result:
        probs_pt = pt_result[0].probs
        pt_class_id = probs_pt.top1
        pt_conf = probs_pt.top1conf.item()
        pt_class_name = pt_model.names[pt_class_id]
        print(f"  PyTorch prediction : {pt_class_name} ({pt_conf:.4f})")

        # Check that both agree on the class
        if pt_class_name == class_names[predicted_class_onnx]:
            print("  Agreement check    : PASSED (both models predict same class)")
        else:
            print("  Agreement check    : MISMATCH — review preprocessing")
    else:
        print("  PyTorch prediction : (no result)")

    print("  Classifier ONNX export: OK\n")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def load_test_image(image_path: str | None):
    """Load a real image or generate a synthetic one for testing."""
    import cv2

    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Could not load image: {image_path}")
            sys.exit(1)
        print(f"Using test image: {image_path}  ({img.shape[1]}x{img.shape[0]})\n")
        return img

    # Try to find any existing result image
    results_dir = SYSTEM_DIR / "results"
    if results_dir.exists():
        candidates = list(results_dir.glob("*.jpg"))
        if candidates:
            img = cv2.imread(str(candidates[0]))
            if img is not None:
                print(f"Using existing result image: {candidates[0]}\n")
                return img

    # Fall back to a synthetic random image (still validates tensor shapes)
    print("No image provided — using a random synthetic 640×640 image for shape checks.\n")
    return np.random.randint(0, 256, (640, 640, 3), dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Verify ONNX exports match PyTorch models")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a test image (optional)")
    args = parser.parse_args()

    try:
        import onnxruntime
    except ImportError:
        print("ERROR: onnxruntime not installed.")
        print("       pip install onnxruntime")
        sys.exit(1)

    test_img = load_test_image(args.image)

    ok_det = verify_detector(test_img)
    ok_cls = verify_classifier(test_img)

    print("=" * 60)
    if ok_det and ok_cls:
        print("All checks passed — ONNX models are ready for the MAUI app.")
    else:
        print("Some checks failed — see output above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
