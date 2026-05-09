# SeedCounterYOLOv8 — Codebase Documentation

Last updated: April 2026

---

## What This Project Does

A two-stage wheat seed defect detection system that runs entirely on an Android phone with no internet connection:

1. **Stage 1 — Detection**: A YOLOv8 object detector (`best.pt`) localises individual seeds in a captured photo.
2. **Stage 2 — Classification**: A YOLOv8s-cls convolutional neural network (`wheat_classifier.pt`) categorises each detected seed as **whole** (healthy) or **broken** (defective).

The system operates as a mobile application: the user photographs a seed tray, and the app returns a count of whole and broken seeds overlaid with colour-coded bounding boxes.

---

## System Architecture

### Two-stage pipeline (detect → classify)

Rather than training a single end-to-end model, the system separates localisation from classification. The rationale is practical: the existing detector (`best.pt`, trained on four seed species) was reused directly, avoiding the need to re-annotate thousands of images at bounding-box level for defect categories. Only image-level labels (broken/whole) were required for classifier training, which are far cheaper to produce.

### On-device ONNX inference

Both models are exported to the Open Neural Network Exchange (ONNX) format and bundled within the app binary. Inference is executed locally on the device using Microsoft ONNX Runtime 1.20.1, with no network dependency. This design eliminates server latency, data transmission costs, and connectivity requirements — important for field deployment.

### .NET MAUI for Android

The application is built on .NET Multi-platform App UI (MAUI), targeting `net10.0-android` with arm64 architecture. MAUI was selected for its .NET ecosystem compatibility and cross-platform capability. Image decoding and annotation rendering use SkiaSharp, a hardware-accelerated 2D graphics library.

---

## Project Structure

```
SeedCounterYOLOv8/
│
├── best.pt                              # YOLOv8 detector (4 classes: Paddy/Peas/Soybean/Wheat)
├── wheat_classifier_android.onnx        # Original classifier ONNX (March 2026 Colab training)
├── wheat_classifier_android.pt          # Original classifier checkpoint
│
├── mobile_app/                          # .NET MAUI Android application
│   ├── SeedCounter.csproj               # Project file (net10.0-android, arm64)
│   ├── MauiProgram.cs                   # DI registration, SkiaSharp setup
│   ├── MainPage.xaml                    # UI: guidance overlay, image display, count cards
│   ├── MainPage.xaml.cs                 # Logic: camera, gallery, inference dispatch, save-for-training
│   ├── Models/
│   │   └── DetectionResult.cs           # BoundingBox, SeedDetection, SeedAnalysisResult records
│   ├── Services/
│   │   └── OnnxInferenceService.cs      # Full two-stage inference pipeline (ONNX Runtime)
│   ├── Resources/Raw/
│   │   ├── detector.onnx                # Exported detector (44.7 MB)
│   │   └── classifier.onnx              # Exported classifier (20.3 MB)
│   └── Platforms/Android/
│       └── AndroidManifest.xml          # Camera + storage permissions
│
└── wheat_defect_system/                 # Python ML pipeline
    ├── models/
    │   ├── wheat_classifier.pt          # Current classifier checkpoint
    │   └── classifier.onnx              # Classifier ONNX (reference copy)
    ├── scripts/
    │   ├── process_data.py              # HEIC→JPG, video frame extraction, seed cropping
    │   ├── train_classifier.py          # Trains classifier from scratch
    │   ├── augment_data.py              # 7 augmentation variants per image (rot, flip, brightness)
    │   ├── extract_crops.py             # Extracts labelled crops from single-class phone photos
    │   ├── extract_mixed_crops.py       # Extracts + auto-labels crops from mixed-class photos
    │   ├── retrain_classifier.py        # Fine-tunes classifier on new crops, re-exports ONNX
    │   ├── process_android_data.py      # Processes Android/Broken, Whole, Mixed folders
    │   ├── auto_label.py                # Auto-labels phone images with best.pt (for detector retraining)
    │   ├── retrain_detector.py          # Fine-tunes best.pt on phone images, re-exports ONNX
    │   ├── run_inference.py             # PC-based two-stage inference (for testing/validation)
    │   ├── export_onnx.py               # Exports both models → mobile_app/Resources/Raw/
    │   ├── verify_onnx.py               # Validates ONNX outputs match PyTorch outputs
    │   └── zip_for_colab.py             # Packages crops + model for Google Colab upload
    ├── data/
    │   ├── raw/
    │   │   ├── broken/                  # Original HEIC/MOV broken seed images
    │   │   ├── whole/                   # Original HEIC/MOV whole seed images
    │   │   ├── Android/                 # Android phone images (Broken/, Whole/, Mixed/)
    │   │   ├── Lightning_mixed/         # 66 phone photos — mixed seeds, varied lighting (April 2026)
    │   │   └── spaced/                  # Spaced seed arrangement images
    │   ├── processed/                   # Converted JPG images
    │   ├── crops/                       # Original seed crops (8,608 total)
    │   ├── lightning_crops/             # Crops from Lightning_mixed (5,696 total)
    │   │   ├── broken/                  # 4,181 auto-labeled + rotation-augmented broken crops
    │   │   ├── whole/                   # 4,008 whole crops (1,002 original + 3x rotations)
    │   │   └── uncertain/               # 403 low-confidence crops for manual review
    │   └── dataset/                     # Train/val split (80/20)
    ├── training_logs/                   # Training outputs, loss curves, confusion matrices
    └── wheat_defect_colab.ipynb         # Google Colab training notebook (GPU)
```

---

## The Inference Pipeline (OnnxInferenceService.cs)

The inference pipeline as of April 2026 incorporates three stages:

```
Phone photo (high-resolution JPEG)
        │
        ▼
  EXIF Orientation Correction          (SKCodec → ApplyExifOrientation)
        │
        ▼
  CLAHE Illumination Normalisation     (Contrast Limited Adaptive Histogram
        │                               Equalization on luminance channel,
        │                               128×128 tiles, clipLimit=2.5)
        ▼
  Letterbox to 640×640                 (grey padding, aspect ratio preserved)
        │
        ▼
  Stage 1 — Detector ONNX              input  [1, 3, 640, 640] float32
        │                              output [1, 8, 8400]
        │                              filter: wheat class (index 3)
        │                              confidence ≥ 0.15, NMS IoU ≤ 0.50
        ▼
  N bounding boxes (original image coordinates)
        │
    for each seed box:
        ├─ Crop + 5px padding
        ├─ Resize shorter edge to 224, CenterCrop 224×224
        ├─ Normalise to [0, 1]  (÷ 255 only — ONNX model contains
        │                        ImageNet normalisation internally)
        ├─ Stage 2 — Classifier ONNX   input  [1, 3, 224, 224] float32
        │                              output [1, 2]: [prob_broken, prob_whole]
        └─ Label: "whole" or "broken"  (threshold: prob_broken ≥ 0.50)
        │
        ▼
  Draw coloured bounding boxes + summary overlay (SkiaSharp)
  Return annotated JPEG bytes + detection counts
```

### Key constants

| Constant | Value | Notes |
|---|---|---|
| Detector input size | 640 × 640 | Letterboxed with grey (114,114,114) padding |
| Classifier input size | 224 × 224 | Resize(224) + CenterCrop(224) |
| Wheat class index | 3 | best.pt classes: 0=Paddy, 1=Peas, 2=Soybean, 3=Wheat |
| Detection confidence threshold | 0.15 | Lowered from 0.25 to improve recall on touching seeds |
| NMS IoU threshold | 0.50 | |
| Classifier normalisation | None (external) | ONNX graph contains ImageNet normalisation internally |
| Class 0 | "broken" | Ultralytics alphabetical class ordering |
| Class 1 | "whole" | Ultralytics alphabetical class ordering |
| CLAHE tile size | 128 × 128 px | Balances quality vs. processing time |
| CLAHE clip limit | 2.5 | Prevents over-amplification of noise |

---

## Illumination Normalisation — CLAHE

### Motivation

In field conditions, seed trays are frequently photographed under non-uniform lighting — for example, overhead lighting that illuminates one side of the tray more strongly than the other. Global preprocessing methods (e.g. histogram stretching, gamma correction) normalise the image based on the global pixel distribution and therefore fail to compensate for localised dark regions. Seeds in dark areas had pixel intensities below the detector's effective sensitivity range, leading to missed detections.

### Method

Contrast Limited Adaptive Histogram Equalization (CLAHE) addresses this by operating locally. The algorithm:

1. **Tile decomposition**: The image is divided into non-overlapping rectangular tiles (128 × 128 pixels). Each tile is processed independently.
2. **Histogram construction**: For each tile, a histogram of the luminance channel (Y = 0.299R + 0.587G + 0.114B) is computed.
3. **Clip and redistribute**: Histogram bins exceeding the clip limit (proportional to tile area and clipLimit parameter) are clipped. The excess frequency is redistributed uniformly across all bins, limiting over-amplification of noise in uniform regions.
4. **CDF mapping**: A cumulative distribution function (CDF) is computed from the clipped histogram and used to construct an equalisation look-up table (LUT) for the tile.
5. **Bilinear interpolation**: To avoid block artefacts at tile boundaries, each output pixel is computed as a bilinear blend of the four surrounding tile LUTs.
6. **Colour preservation**: Since equalisation is applied to the luminance channel only, the R, G, B channels are scaled proportionally by the luminance gain factor (`newLuma / oldLuma`), preserving the chromatic information used by the classifier.

### Effect

CLAHE normalises local contrast independently in each region, ensuring that seeds in darker image areas are brightened relative to their local neighbourhood. The detector subsequently operates on a more perceptually uniform image, improving recall of seeds that were previously below detection threshold due to shadow or uneven illumination.

---

## Classifier Training

### Original training (February 2026)

| Parameter | Value |
|---|---|
| Architecture | YOLOv8s-cls |
| Input size | 224 × 224 |
| Training data | 8,608 crops — 3,862 broken, 4,746 whole |
| Source | iPhone HEIC images + MOV videos |
| Train/val split | 80% / 20% |
| Top-1 accuracy | 99.8% |

### Extended training with Lightning_mixed data (April 2026)

A new dataset of 66 phone photographs was captured under varied lighting conditions, each containing a mixture of broken and whole seeds. This dataset was processed through a two-stage auto-labeling pipeline:

1. **Detection**: `best.pt` was applied to each image (confidence 0.15, IoU 0.50) to localise individual seeds and produce crops.
2. **Auto-labeling**: The existing classifier (`wheat_classifier_android.onnx`) was applied to each crop. Crops with classifier confidence ≥ 0.85 were assigned to `broken/` or `whole/` accordingly; crops below threshold were written to `uncertain/` for manual review.
3. **Class balancing**: The whole-seed class (1,002 crops) was augmented with 90°, 180°, and 270° rotations to yield 4,008 crops, approximately matching the broken-seed count (4,181 crops).

| Category | Count |
|---|---|
| Auto-labeled broken crops | 4,181 |
| Auto-labeled whole crops (after augmentation) | 4,008 |
| Uncertain crops (manual review) | 403 |
| Total usable crops | 8,189 |

The extended classifier was trained on Google Colab (T4 GPU) using `retrain_classifier.py` with the `--mix` flag to blend the new crops with the original 8,608 lab crops.

---

## Critical Bug: ONNX Classifier Preprocessing (Fixed April 2026)

### Symptom

Whole seeds were consistently classified as broken in the mobile app. The same model produced correct classifications when run via the Python `run_inference.py` script on a PC.

### Root Cause

Ultralytics YOLOv8 classification models exported to ONNX include ImageNet normalisation (mean subtraction and standard deviation division) **baked into the ONNX computational graph itself**. When Ultralytics runs an ONNX classification model internally, it applies a `Normalize(mean=[0,0,0], std=[1,1,1])` transform — i.e., no external normalisation.

The C# inference code (`OnnxInferenceService.cs`) was incorrectly applying ImageNet normalisation externally:

```csharp
// Incorrect — double-normalises
tensor[0, 0, y, x] = (px.Red / 255f - 0.485f) / 0.229f;
```

This resulted in inputs to the ONNX model being normalised twice: once by the application code and once by the ONNX graph. The resulting tensor values were outside the distribution the model was trained on, producing systematically incorrect classifications.

### Diagnosis

A Python diagnostic script compared inference results from three configurations on identical crops:
1. Ultralytics `.predict()` on the `.pt` model — correct
2. Raw ONNX Runtime with `classify_transforms` (Resize(256) + CenterCrop(224) + ImageNet normalise) — incorrect
3. Raw ONNX Runtime with `[0,1]`-only normalisation — correct

This isolated the bug to the external normalisation step. Inspection of the Ultralytics ONNX classify transforms confirmed `mean=[0,0,0], std=[1,1,1]`.

A secondary issue was also identified: the resize scale used `ClassifierScaleSize = 256` (Resize to 256, then CenterCrop to 224), whereas Ultralytics uses `Resize(224) + CenterCrop(224)` for ONNX inference.

### Fix

```csharp
// Correct — model handles normalisation internally
tensor[0, 0, y, x] = px.Red   / 255f;
tensor[0, 1, y, x] = px.Green / 255f;
tensor[0, 2, y, x] = px.Blue  / 255f;
```

`ClassifierScaleSize` was also corrected from 256 to 224.

---

## Bug History

### EXIF Rotation Bug — Fixed March 2026

**Symptom**: All seeds classified as "broken"; bounding boxes in wrong positions.

**Root cause**: `SKBitmap.Decode()` ignores EXIF orientation metadata. Portrait photos (EXIF `RightTop`, value 6) were decoded as landscape (4032×3024), causing the model to receive a sideways image.

**Fix**: Replaced `SKBitmap.Decode()` with `DecodeWithExifOrientation()`, which reads `SKCodec.EncodedOrigin` and applies the corresponding rotation transform before any inference steps.

---

### ONNX Classifier Double-Normalisation Bug — Fixed April 2026

See *Critical Bug* section above.

---

## App UI

```
┌─────────────────────────────────────┐
│     Wheat Seed Defect Counter       │
│   Take or pick a photo to analyse   │
├─────────────────────────────────────┤
│                                     │
│   [Image area]                      │
│   - Placeholder (no image)          │
│   - Annotated result image          │
│   - Loading spinner (during AI)     │
│   - Guidance overlay (first launch) │
│                                     │
├─────────────────────────────────────┤
│  TOTAL │  WHOLE  │  BROKEN          │
│   42   │   38    │    4             │
├─────────────────────────────────────┤
│  📷 Camera │ 🖼 Gallery │ 💾 Save   │
│  [status label]                     │
└─────────────────────────────────────┘
```

**Guidance overlay**: Displayed on first launch with capture tips (distance 30–40 cm, even lighting, tray framing). Persisted via `Preferences.Default`. Dismissed by "Got it" or auto-hidden after first successful analysis.

**💾 Save for Training**: Appears after any photo is loaded. Saves the raw unannotated photo to device storage (`Pictures/SeedTraining/`) for later transfer and use in retraining pipelines.

---

## Training Data Summary

| Dataset | Source | Broken | Whole | Total |
|---|---|---|---|---|
| Original lab crops | iPhone HEIC + MOV | 3,862 | 4,746 | 8,608 |
| Android phone crops | Android camera | varies | varies | added to above |
| Lightning_mixed crops | Android camera, varied lighting | 4,181 | 4,008 | 8,189 |
| **Combined (Colab training)** | All sources | **~22,909** | **~30,080** | **~52,989** |

---

## Retraining Workflows

### Classifier retraining (mixed images)

For photos containing both broken and whole seeds:

```bash
# Step 1: detect + auto-label crops
python wheat_defect_system/scripts/extract_mixed_crops.py \
    --input  wheat_defect_system/data/raw/Lightning_mixed/ \
    --output wheat_defect_system/data/lightning_crops/

# Step 2: review uncertain/ folder, move to broken/ or whole/

# Step 3: fine-tune (mix with original lab data)
python wheat_defect_system/scripts/retrain_classifier.py \
    --crops wheat_defect_system/data/lightning_crops/ --mix

# Step 4: rebuilt app
cd mobile_app
dotnet build -t:Run -f net10.0-android -c Debug -p:RuntimeIdentifier=android-arm64
```

### Classifier retraining via Google Colab (recommended for large datasets)

```bash
# Package data
python wheat_defect_system/scripts/zip_for_colab.py
# Upload colab_crops.zip + wheat_classifier.zip to Google Drive
# Open wheat_defect_system/wheat_defect_colab.ipynb in Colab
# Runtime → T4 GPU → Run all cells
# Download classifier.onnx → copy to mobile_app/Resources/Raw/
```

### Detector retraining (phone image domain gap)

```bash
python wheat_defect_system/scripts/auto_label.py \
    --images path/to/phone_photos/ \
    --output wheat_defect_system/data/phone_labeled/
# Review labels with labelImg
python wheat_defect_system/scripts/retrain_detector.py \
    --data wheat_defect_system/data/phone_labeled/data.yaml --epochs 25
```

---

## Build & Deploy

### Requirements
- .NET 10 SDK with MAUI Android workload
- Android device: arm64 (64-bit), Android 5.0+, USB debugging enabled
- ADB: `C:\Program Files (x86)\Android\android-sdk\platform-tools\adb.exe`

### Commands
```bash
# Verify device connected (PowerShell)
& "C:\Program Files (x86)\Android\android-sdk\platform-tools\adb.exe" devices

# Build + deploy
cd mobile_app
dotnet build -t:Run -f net10.0-android -c Debug -p:RuntimeIdentifier=android-arm64
```

---

## Known Issues & Open Items

| Issue | Status | Notes |
|---|---|---|
| Detector misses touching/overlapping seeds | Open | Confidence at 0.15, IoU at 0.50. Long-term: retrain with touching seed examples |
| Detector domain gap (trained on lab photos) | Open | CLAHE compensates at inference; proper fix is retraining detector on phone images |
| Uncertain crops from Lightning_mixed | Open | 403 crops in `lightning_crops/uncertain/` awaiting manual review |
| Nexus 5 (32-bit ARM) not supported | By design | .NET 10 dropped armeabi-v7a |
| ONNX Runtime page-size warning (Android 16) | Non-critical | Warning only; will be resolved in a future ORT release |
