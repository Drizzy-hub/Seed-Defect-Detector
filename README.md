# SeedCounterYOLOv8 — Wheat Seed Defect Detection

A two-stage computer vision system that counts wheat seeds in a single
photograph and classifies each seed as **whole** or **broken**. The system
ships as both a Python pipeline (for desktop / Colab use) and a fully offline
.NET MAUI Android application that runs the same models on-device via ONNX
Runtime.

---

## Dataset / Raw Images

The raw photographs and videos used to train and evaluate the system are too
large to host inside this repository. They are available on Google Drive:

**Raw image and video data:** https://drive.google.com/drive/folders/1t3PVo7pbxa-Q3uBA5lD0WocOqUgwwhBK?usp=drive_link

After downloading, place the contents under
`wheat_defect_system/data/raw/` and run
`python wheat_defect_system/scripts/process_data.py` to regenerate the
`processed/`, `crops/`, and `dataset/` folders that the training scripts
expect. The directory layout is documented in
[`wheat_defect_system/README.md`](wheat_defect_system/README.md) and in
Appendix C of the project report.

---

## Repository Layout

```
.
├── best.pt                              # Stage 1 detector (YOLOv8)
├── yolov8s-cls.pt                       # Pretrained classifier base
├── wheat_classifier_android.{pt,onnx}   # Mobile-deployed classifier
├── Seed_Classification_and_Detection_using_YOLOv8.ipynb
├── mobile_app/                          # .NET MAUI Android app (ARM64)
│   ├── MainPage.xaml(.cs)               # UI + camera/gallery/save logic
│   ├── Services/OnnxInferenceService.cs # On-device inference pipeline
│   ├── Models/DetectionResult.cs
│   └── Resources/Raw/                   # Bundled detector + classifier ONNX
└── wheat_defect_system/                 # Training + inference pipeline
    ├── scripts/                         # process_data, train, retrain, infer
    ├── models/                          # Trained .pt and .onnx weights
    ├── *.ipynb                          # Colab notebooks
    └── README.md
```

The `wheat_defect_system/data/` folder is not tracked in git; it is
regenerated locally from the Google Drive raw data using `process_data.py`.

---

## Quick Start (Python pipeline)

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # PowerShell / cmd
# source venv/bin/activate     # bash / zsh

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the raw images from the Drive link above and unpack them under
#    wheat_defect_system/data/raw/

# 4. Regenerate the processed dataset
python wheat_defect_system/scripts/process_data.py

# 5. Run inference on an image, folder, or video
python wheat_defect_system/scripts/run_inference.py --source path/to/image.jpg
```

Annotated outputs are written to `wheat_defect_system/results/`. Whole seeds
are drawn in green, broken seeds in red.

---

## Mobile App (.NET MAUI, Android ARM64)

```powershell
cd mobile_app
dotnet build -t:Run -f net10.0-android -c Debug -p:RuntimeIdentifier=android-arm64
```

The two ONNX models bundled in `mobile_app/Resources/Raw/` are loaded by
`OnnxInferenceService.cs` at startup, so the app runs entirely offline once
installed. A first-launch guidance overlay coaches the user on framing,
distance, and lighting; a *Save for Training* button writes raw photographs to
`Pictures/SeedTraining/` for later contribution to the retraining pipeline.

---

## Models and Performance

| Stage | Model | Input | Output | Accuracy |
|-------|-------|-------|--------|----------|
| Detection | YOLOv8 (`best.pt`) | 640 × 640 RGB | bounding boxes (filter on wheat class) | ~97% mAP50 |
| Classification | YOLOv8s-cls (`wheat_classifier.pt`) | 224 × 224 RGB | softmax over `{broken, whole}` | 99.8% top-1 |

Confidence threshold for detection is set to 0.15 (lowered from the 0.25
default) to improve recall on touching seeds, with NMS IoU 0.50.

---

## Documentation

- [`wheat_defect_system/README.md`](wheat_defect_system/README.md) —
  step-by-step training pipeline, dataset structure, and key terminology.
- [`CodebaseDocumentation.MD`](CodebaseDocumentation.MD) — full codebase
  walkthrough and module-by-module reference.
- [`MobilePlan.MD`](MobilePlan.MD) — mobile app architecture and design
  decisions.
- A formal technical report (PDF/DOCX) accompanies the project but is hosted
  separately from this repository.

---

## License / Attribution

Built on top of [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
and [Microsoft ONNX Runtime](https://onnxruntime.ai/). See the report
references for academic citations.
