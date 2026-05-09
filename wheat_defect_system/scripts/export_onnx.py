"""
ONNX Export Script for MAUI Android App
========================================
Exports both the detector and classifier to ONNX format so they can be
bundled inside a .NET MAUI Android app using Microsoft.ML.OnnxRuntime.

Run from the project root or wheat_defect_system folder:
    python wheat_defect_system/scripts/export_onnx.py
    -- or --
    cd wheat_defect_system && python scripts/export_onnx.py

Output files (placed in wheat_defect_system/models/):
    detector.onnx    - YOLOv8 seed detector  (input: 1x3x640x640)
    classifier.onnx  - YOLOv8 defect classifier (input: 1x3x224x224)

After exporting, copy both .onnx files into your MAUI project:
    Resources/Raw/detector.onnx
    Resources/Raw/classifier.onnx

In your .csproj, mark them as MauiAsset:
    <MauiAsset Include="Resources\\Raw\\*.onnx" />
"""

import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
SYSTEM_DIR   = SCRIPT_DIR.parent
ROOT_DIR     = SYSTEM_DIR.parent

DETECTOR_PT    = ROOT_DIR   / "best.pt"
CLASSIFIER_PT  = SYSTEM_DIR / "models" / "wheat_classifier.pt"

# Primary output: directly into the MAUI app's raw assets folder
MAUI_ASSETS_DIR = ROOT_DIR / "mobile_app" / "Resources" / "Raw"
# Fallback / local copy: kept alongside the .pt models for reference
MODELS_DIR      = SYSTEM_DIR / "models"

OUTPUT_DIR = MAUI_ASSETS_DIR   # export goes here

# Export settings
DETECTOR_IMGSZ    = 640   # Must match what best.pt was trained with
CLASSIFIER_IMGSZ  = 224   # Must match IMAGE_SIZE in train_classifier.py
OPSET             = 12    # ONNX opset — 12 is widely supported on Android


def check_prerequisites():
    """Verify required model files exist before we start."""
    missing = []
    if not DETECTOR_PT.exists():
        missing.append(str(DETECTOR_PT))
    if not CLASSIFIER_PT.exists():
        missing.append(str(CLASSIFIER_PT))

    if missing:
        print("ERROR: Missing model files:")
        for f in missing:
            print(f"  {f}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Prerequisites OK.\n")
    print(f"ONNX files will be written to: {OUTPUT_DIR}\n")


def print_model_io(onnx_path: Path):
    """
    Print input/output tensor names and shapes.
    You NEED these values to write the C# inference code.
    """
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        print("  Inputs:")
        for inp in model.graph.input:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            dtype = inp.type.tensor_type.elem_type
            print(f"    name='{inp.name}'  shape={shape}  dtype={dtype}")
        print("  Outputs:")
        for out in model.graph.output:
            shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
            dtype = out.type.tensor_type.elem_type
            print(f"    name='{out.name}'  shape={shape}  dtype={dtype}")
    except ImportError:
        print("  (install 'onnx' package to see tensor details: pip install onnx)")


def export_detector():
    """
    Export best.pt -> detector.onnx

    ONNX output layout (no NMS applied — NMS runs in C#):
        output name : 'output0'
        shape       : [1, 5, 8400]
                       ^ batch
                          ^ cx, cy, w, h, seed_confidence
                                    ^ 8400 anchor predictions

    Pre-processing expected by the model (implement in C#):
        1. Resize image to 640×640 (letterbox with grey padding)
        2. Convert BGR->RGB
        3. Normalise pixels to [0.0, 1.0]  (divide by 255)
        4. Reorder to NCHW: [1, 3, 640, 640]
        5. Use float32

    Post-processing (implement in C#):
        1. Transpose output0 from [1,5,8400] -> [8400,5]
        2. Filter rows where col[4] (confidence) >= threshold (e.g. 0.15)
        3. Convert cx,cy,w,h -> x1,y1,x2,y2 (scale back to original image)
        4. Apply Non-Maximum Suppression (IoU threshold ~0.5)
        5. Each surviving row gives you a seed bounding box
    """
    print("=" * 60)
    print("Exporting DETECTOR  (best.pt -> detector.onnx)")
    print("=" * 60)

    from ultralytics import YOLO
    model = YOLO(str(DETECTOR_PT))

    output_path = model.export(
        format="onnx",
        imgsz=DETECTOR_IMGSZ,
        opset=OPSET,
        simplify=True,   # Simplify graph for smaller file & better compatibility
        dynamic=False,   # Fixed batch=1 for mobile (simpler C# code)
        half=False,      # float32 — OnnxRuntime Mobile supports fp32 reliably
    )

    # Rename to a predictable name
    exported = Path(output_path)
    dest = OUTPUT_DIR / "detector.onnx"
    exported.replace(dest)

    # Also keep a copy in models/ for reference / verify_onnx.py
    import shutil
    shutil.copy2(dest, MODELS_DIR / "detector.onnx")

    size_mb = dest.stat().st_size / 1_048_576
    print(f"\nSaved: {dest}  ({size_mb:.1f} MB)")
    print_model_io(dest)
    return dest


def export_classifier():
    """
    Export wheat_classifier.pt -> classifier.onnx

    ONNX output layout:
        output name : 'output0'
        shape       : [1, 2]
                       ^ batch
                          ^ [prob_broken, prob_whole]   (softmax applied)

    Class order (alphabetical, as Ultralytics sets them):
        index 0 -> 'broken'
        index 1 -> 'whole'

    Pre-processing expected by the model (implement in C#):
        1. Resize the CROPPED seed image to 224×224
        2. Convert BGR->RGB
        3. Normalise with ImageNet stats:
              pixel = (pixel/255 - mean) / std
              mean = [0.485, 0.456, 0.406]
              std  = [0.229, 0.224, 0.225]
        4. Reorder to NCHW: [1, 3, 224, 224]
        5. Use float32

    Post-processing (implement in C#):
        1. Read output0[0,0] -> probability it is 'broken'
        2. Read output0[0,1] -> probability it is 'whole'
        3. Pick the class with higher probability
        4. Use a confidence threshold (e.g. 0.5) to mark as 'unknown'
    """
    print("\n" + "=" * 60)
    print("Exporting CLASSIFIER  (wheat_classifier.pt -> classifier.onnx)")
    print("=" * 60)

    from ultralytics import YOLO
    model = YOLO(str(CLASSIFIER_PT))

    # Print the class names so we know the index order
    print(f"Classifier classes: {model.names}")

    output_path = model.export(
        format="onnx",
        imgsz=CLASSIFIER_IMGSZ,
        opset=OPSET,
        simplify=True,
        dynamic=False,
        half=False,
    )

    exported = Path(output_path)
    dest = OUTPUT_DIR / "classifier.onnx"
    exported.replace(dest)

    import shutil
    shutil.copy2(dest, MODELS_DIR / "classifier.onnx")

    size_mb = dest.stat().st_size / 1_048_576
    print(f"\nSaved: {dest}  ({size_mb:.1f} MB)")
    print_model_io(dest)
    return dest


def print_maui_summary(detector_path: Path, classifier_path: Path):
    """Print actionable next steps for the MAUI project."""
    print("\n" + "=" * 60)
    print("NEXT STEPS — MAUI Android Integration")
    print("=" * 60)
    print(f"""
1. Copy the ONNX files into your MAUI project:
   {detector_path}    ->  YourMauiApp/Resources/Raw/detector.onnx
   {classifier_path}  ->  YourMauiApp/Resources/Raw/classifier.onnx

2. In YourMauiApp.csproj add:
   <ItemGroup>
     <MauiAsset Include="Resources\\Raw\\detector.onnx" />
     <MauiAsset Include="Resources\\Raw\\classifier.onnx" />
   </ItemGroup>

3. Add the NuGet package:
   dotnet add package Microsoft.ML.OnnxRuntime  (version 1.17+)
   -- or for Android-specific optimised build --
   dotnet add package Microsoft.ML.OnnxRuntime.Extensions

4. Load models at app startup (copy from Assets to a writable path):
   var detectorBytes  = await LoadAssetAsync("detector.onnx");
   var classifierBytes = await LoadAssetAsync("classifier.onnx");
   var detectorSession  = new InferenceSession(detectorBytes);
   var classifierSession = new InferenceSession(classifierBytes);

5. Inference pipeline (per image):
   a) Run detector  -> get bounding boxes (see pre/post-processing notes above)
   b) For each box  -> crop + resize to 224×224 -> run classifier
   c) Aggregate counts: whole / broken / total
   d) Draw overlays on image and display

See verify_onnx.py to confirm the ONNX outputs match the original models.
""")


def main():
    print("Wheat Defect ONNX Exporter")
    print("Target: .NET MAUI Android App (Microsoft.ML.OnnxRuntime)\n")

    check_prerequisites()

    detector_out   = export_detector()
    classifier_out = export_classifier()

    print_maui_summary(detector_out, classifier_out)

    print("\nExport complete!")


if __name__ == "__main__":
    main()
