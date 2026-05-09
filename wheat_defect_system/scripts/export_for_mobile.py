"""
Export wheat defect models to ONNX format for .NET MAUI on-device inference.

Exports two models:
  - detector.onnx    : YOLOv8 seed detector  (input 640x640)
  - classifier.onnx  : YOLOv8 defect classifier (input 224x224)

Outputs go to:  wheat_defect_system/models/mobile_export/
Copy both .onnx files into your MAUI project under Resources/Raw/

Run from the wheat_defect_system folder:
    python scripts/export_for_mobile.py

Optional flags:
    --fp16          Export in FP16 (half precision) — ~2x smaller, <1% accuracy drop
    --verify        Run a dummy inference after export to confirm shapes (default: on)
    --no-verify     Skip post-export verification
"""

import argparse
import sys
import shutil
from pathlib import Path

import numpy as np

# ── Path setup (same convention as other scripts) ────────────────────────────
SYSTEM_DIR = Path(__file__).parent.parent
ROOT_DIR   = SYSTEM_DIR.parent

sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO

# ── Model paths ───────────────────────────────────────────────────────────────
DETECTOR_PT   = ROOT_DIR   / "best.pt"
CLASSIFIER_PT = SYSTEM_DIR / "models" / "wheat_classifier.pt"

# ── Export destination ────────────────────────────────────────────────────────
EXPORT_DIR = SYSTEM_DIR / "models" / "mobile_export"

# ── ONNX export settings ──────────────────────────────────────────────────────
DETECTOR_IMGSZ   = 640
CLASSIFIER_IMGSZ = 224
OPSET            = 17   # ONNX opset 17 — supported by Microsoft.ML.OnnxRuntime ≥ 1.16


# ─────────────────────────────────────────────────────────────────────────────

def _file_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def export_detector(fp16: bool) -> Path:
    """Export best.pt → detector.onnx"""
    print("\n" + "=" * 55)
    print("STEP 1 — Exporting Detector")
    print("=" * 55)
    print(f"  Source : {DETECTOR_PT}")
    print(f"  imgsz  : {DETECTOR_IMGSZ}x{DETECTOR_IMGSZ}")
    print(f"  FP16   : {fp16}")
    print(f"  opset  : {OPSET}")

    if not DETECTOR_PT.exists():
        raise FileNotFoundError(f"Detector model not found: {DETECTOR_PT}")

    model = YOLO(str(DETECTOR_PT))
    model.export(
        format="onnx",
        imgsz=DETECTOR_IMGSZ,
        simplify=True,   # Folds constants, removes unused nodes — smaller graph
        opset=OPSET,
        half=fp16,
        dynamic=False,   # Fixed batch=1 for mobile (avoids dynamic-axes overhead)
    )

    # Ultralytics writes next to the source .pt
    raw_out = DETECTOR_PT.with_suffix(".onnx")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXPORT_DIR / "detector.onnx"
    shutil.move(str(raw_out), str(dest))

    print(f"\n  Saved  : {dest}")
    print(f"  Size   : {_file_mb(dest):.1f} MB")
    return dest


def export_classifier(fp16: bool) -> Path:
    """Export wheat_classifier.pt → classifier.onnx"""
    print("\n" + "=" * 55)
    print("STEP 2 — Exporting Classifier")
    print("=" * 55)
    print(f"  Source : {CLASSIFIER_PT}")
    print(f"  imgsz  : {CLASSIFIER_IMGSZ}x{CLASSIFIER_IMGSZ}")
    print(f"  FP16   : {fp16}")
    print(f"  opset  : {OPSET}")

    if not CLASSIFIER_PT.exists():
        raise FileNotFoundError(f"Classifier model not found: {CLASSIFIER_PT}")

    model = YOLO(str(CLASSIFIER_PT))
    model.export(
        format="onnx",
        imgsz=CLASSIFIER_IMGSZ,
        simplify=True,
        opset=OPSET,
        half=fp16,
        dynamic=False,
    )

    raw_out = CLASSIFIER_PT.with_suffix(".onnx")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXPORT_DIR / "classifier.onnx"
    shutil.move(str(raw_out), str(dest))

    print(f"\n  Saved  : {dest}")
    print(f"  Size   : {_file_mb(dest):.1f} MB")
    return dest


def verify_onnx(detector_path: Path, classifier_path: Path):
    """
    Run a dummy inference through both exported ONNX models using onnxruntime.
    Prints input/output tensor names and shapes — copy these into your C# code.
    """
    print("\n" + "=" * 55)
    print("STEP 3 — Verifying Exported Models")
    print("=" * 55)

    try:
        import onnxruntime as ort
    except ImportError:
        print("  [skip] onnxruntime not installed. Run: pip install onnxruntime")
        print("  Models were exported successfully but shapes could not be verified.")
        return

    # ── Detector ─────────────────────────────────────────────────────────────
    print(f"\n  Detector: {detector_path.name}")
    det_sess = ort.InferenceSession(str(detector_path),
                                    providers=["CPUExecutionProvider"])

    det_inputs  = det_sess.get_inputs()
    det_outputs = det_sess.get_outputs()

    print("  Inputs:")
    for inp in det_inputs:
        print(f"    name='{inp.name}'  shape={inp.shape}  dtype={inp.type}")

    print("  Outputs:")
    for out in det_outputs:
        print(f"    name='{out.name}'  shape={out.shape}  dtype={out.type}")

    # Dummy run: [1, 3, 640, 640], values in [0.0, 1.0]
    dummy_det = np.random.rand(1, 3, DETECTOR_IMGSZ, DETECTOR_IMGSZ).astype(np.float32)
    det_result = det_sess.run(None, {det_inputs[0].name: dummy_det})
    print(f"  Dummy output shape: {det_result[0].shape}")
    print("  Detector OK ✓")

    # ── Classifier ───────────────────────────────────────────────────────────
    print(f"\n  Classifier: {classifier_path.name}")
    cls_sess = ort.InferenceSession(str(classifier_path),
                                    providers=["CPUExecutionProvider"])

    cls_inputs  = cls_sess.get_inputs()
    cls_outputs = cls_sess.get_outputs()

    print("  Inputs:")
    for inp in cls_inputs:
        print(f"    name='{inp.name}'  shape={inp.shape}  dtype={inp.type}")

    print("  Outputs:")
    for out in cls_outputs:
        print(f"    name='{out.name}'  shape={out.shape}  dtype={out.type}")

    # Dummy run: [1, 3, 224, 224]
    dummy_cls = np.random.rand(1, 3, CLASSIFIER_IMGSZ, CLASSIFIER_IMGSZ).astype(np.float32)
    cls_result = cls_sess.run(None, {cls_inputs[0].name: dummy_cls})
    print(f"  Dummy output shape: {cls_result[0].shape}")

    # Show class order from classifier (critical for C# label mapping)
    print("\n  Class index mapping (from classifier):")
    cls_model = YOLO(str(CLASSIFIER_PT))
    for idx, name in cls_model.names.items():
        print(f"    index {idx} → '{name}'")

    print("  Classifier OK ✓")


def print_summary(detector_path: Path, classifier_path: Path, fp16: bool):
    print("\n" + "=" * 55)
    print("EXPORT COMPLETE")
    print("=" * 55)
    print(f"\n  Mode : {'FP16 (half precision)' if fp16 else 'FP32 (full precision)'}")
    print(f"\n  Files in: {EXPORT_DIR}")
    print(f"    {detector_path.name:<22} {_file_mb(detector_path):>6.1f} MB  ← copy to MAUI Resources/Raw/")
    print(f"    {classifier_path.name:<22} {_file_mb(classifier_path):>6.1f} MB  ← copy to MAUI Resources/Raw/")

    print("""
  Next steps
  ──────────
  1. Copy both .onnx files into your MAUI project:
       WheatDefectApp/Resources/Raw/detector.onnx
       WheatDefectApp/Resources/Raw/classifier.onnx

  2. Add to your .csproj:
       <MauiAsset Include="Resources\\Raw\\*.onnx" />

  3. NuGet package needed:
       Microsoft.ML.OnnxRuntime  (≥ 1.16)

  4. Detector input tensor  : [1, 3, 640, 640]  — name: 'images'
     Classifier input tensor: [1, 3, 224, 224]  — name: 'images'

  5. Preprocessing (same for both):
       • Resize to target size (with letterbox padding for detector)
       • Pixel values: float32, range [0.0, 1.0]  (divide by 255)
       • Channel order: RGB  (not BGR)
       • Layout: NCHW  [batch, channels, height, width]
""")


def main():
    parser = argparse.ArgumentParser(
        description="Export wheat defect models to ONNX for .NET MAUI"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Export in FP16 half-precision (~2x smaller file, <1%% accuracy drop)"
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-export ONNX verification step"
    )
    args = parser.parse_args()

    print("Wheat Defect Model — ONNX Export for .NET MAUI")
    print("=" * 55)
    print(f"  Detector  : {DETECTOR_PT}")
    print(f"  Classifier: {CLASSIFIER_PT}")
    print(f"  Output dir: {EXPORT_DIR}")

    detector_onnx   = export_detector(args.fp16)
    classifier_onnx = export_classifier(args.fp16)

    if not args.no_verify:
        verify_onnx(detector_onnx, classifier_onnx)

    print_summary(detector_onnx, classifier_onnx, args.fp16)


if __name__ == "__main__":
    main()
