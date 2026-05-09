# Wheat Defect Classification System

A two-stage seed defect detection system for wheat seeds. The system detects individual wheat seeds in an image and classifies each seed as either **whole** (healthy) or **broken** (defective).

---

## Dataset

The raw images and videos referenced throughout this README are not stored in
the git repository (the `data/` directory is intentionally git-ignored
because the derived crops total roughly 1.3 GB). Download the raw source
material from Google Drive:

**Raw images and videos:** https://drive.google.com/drive/folders/1t3PVo7pbxa-Q3uBA5lD0WocOqUgwwhBK?usp=drive_link

After downloading, unpack the contents under `wheat_defect_system/data/raw/`,
then run `python scripts/process_data.py` from this directory to regenerate
`processed/`, `crops/`, and `dataset/`.

---

## Folder Structure

```
wheat_defect_system/
├── scripts/
│   ├── process_data.py       # Step 1: Convert images, extract frames, crop seeds
│   ├── train_classifier.py   # Step 2: Train the defect classifier
│   └── run_inference.py      # Step 3: Run detection + classification
├── data/
│   ├── raw/                  # Original HEIC/MOV files
│   │   ├── broken/           # Images of broken seeds
│   │   └── whole/            # Images of whole seeds
│   ├── processed/            # Converted JPG images
│   │   ├── broken/
│   │   └── whole/
│   ├── crops/                # Individual seed crops (8,608 images)
│   │   ├── broken/           # 3,862 broken seed crops
│   │   └── whole/            # 4,746 whole seed crops
│   └── dataset/              # Train/val split for training
│       ├── train/
│       └── val/
├── models/
│   └── wheat_classifier.pt   # Trained classifier model
├── training_logs/            # Training outputs and visualizations
│   ├── weights/              # Model checkpoints
│   ├── results.csv           # Training metrics
│   ├── results.png           # Training curves
│   ├── confusion_matrix.png  # Confusion matrix
│   └── *.jpg                 # Training batch visualizations
├── results/                  # Inference output images
└── README.md                 # This file
```

---

## Quick Start

```bash
# Navigate to the wheat_defect_system folder
cd wheat_defect_system

# Run inference on an image
python scripts/run_inference.py --source path/to/image.jpg

# Run inference on a folder
python scripts/run_inference.py --source path/to/folder/

# Run inference on a video
python scripts/run_inference.py --source path/to/video.mp4
```

Results are saved to the `results/` folder with colored bounding boxes:
- **Green** = Whole (healthy)
- **Red** = Broken (defective)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        TWO-STAGE PIPELINE                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   INPUT IMAGE                                                           │
│        │                                                                │
│        ▼                                                                │
│   ┌─────────────────────────────────────────┐                          │
│   │         STAGE 1: DETECTION              │                          │
│   │         Model: ../best.pt               │                          │
│   │         Task: Find all seeds in image   │                          │
│   │         Output: Bounding boxes around   │                          │
│   │                 each detected seed      │                          │
│   └─────────────────────────────────────────┘                          │
│        │                                                                │
│        ▼                                                                │
│   ┌─────────────────────────────────────────┐                          │
│   │         CROP EACH SEED                  │                          │
│   │         Extract individual seed images  │                          │
│   └─────────────────────────────────────────┘                          │
│        │                                                                │
│        ▼                                                                │
│   ┌─────────────────────────────────────────┐                          │
│   │         STAGE 2: CLASSIFICATION         │                          │
│   │         Model: models/wheat_classifier.pt│                          │
│   │         Task: Is this seed broken or    │                          │
│   │               whole?                    │                          │
│   │         Output: Class label per seed    │                          │
│   └─────────────────────────────────────────┘                          │
│        │                                                                │
│        ▼                                                                │
│   FINAL OUTPUT: Image with labeled seeds                               │
│   (each seed marked as "whole" or "broken")                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Key Terms Explained

### Detection vs Classification

| Term | What It Does | Example |
|------|--------------|---------|
| **Detection** | Finds WHERE objects are in an image and draws boxes around them | "There are 15 seeds in this image, here are their locations" |
| **Classification** | Determines WHAT category a single object belongs to | "This seed is broken" or "This seed is whole" |

**Why two stages?**
- Detection alone can identify seed types (Paddy, Wheat, etc.) but adding defect categories would multiply the classes
- A separate classifier is more flexible - you can update defect detection without retraining the main detector
- Each model can specialize in its task

---

### Training Terminology

#### Epoch
An **epoch** is one complete pass through the entire training dataset.

Think of it like reading a textbook:
- **1 epoch** = Reading the entire book once
- **50 epochs** = Reading the entire book 50 times

With each read-through (epoch), the model learns the patterns better. Our classifier trained for 50 epochs.

#### Batch Size
The number of images the model looks at before updating its knowledge.

- **Batch size 32** = Look at 32 images, then update
- Larger batches = faster training but need more memory
- We used batch size 32

#### Loss
A number that represents how wrong the model's predictions are.

- **High loss** = Model is making many mistakes
- **Low loss** = Model is making accurate predictions
- During training, we watch the loss decrease (0.693 → 0.29 in epoch 1)

#### Training vs Validation Split
We divided our data:
- **Training set (80%)**: 3,442 images - used to teach the model
- **Validation set (20%)**: 862 images - used to test if the model learned correctly

The validation set is like a practice exam - images the model has never seen during training, to check if it truly learned or just memorized.

#### Accuracy (Top-1 and Top-5)
- **Top-1 Accuracy**: The model's first guess is correct
- **Top-5 Accuracy**: The correct answer is in the model's top 5 guesses

Our model achieved:
- Top-1: 99.8% (almost always correct on first guess)
- Top-5: 100% (always correct within top 5)

---

## What We Did - Step by Step

### Step 1: Data Collection
**What happened:**
- Captured images and videos of wheat seeds using an iPhone
- Images were in HEIC format (Apple's image format)
- Videos were in MOV format

**Data collected:**
- Broken seeds: 78 HEIC images
- Whole seeds: 66 HEIC images + 20 MOV videos

### Step 2: Data Processing (`scripts/process_data.py`)
**What the script does:**

1. **HEIC Conversion** - Converts iPhone's HEIC format to standard JPG
2. **Video Frame Extraction** - Extracts 1 frame per second from videos
3. **Seed Detection** - Runs the detector to find each seed
4. **Cropping** - Cuts out each detected seed as a separate image

**Output:**
```
data/crops/
├── broken/    → 3,862 individual seed images
└── whole/     → 4,746 individual seed images
Total: 8,608 seed crop images
```

### Step 3: Dataset Preparation (`scripts/train_classifier.py`)
**What happens:**

1. **Shuffling**: Randomizes image order
2. **Splitting**: 80% training, 20% validation
3. **Directory structure**:
   ```
   data/dataset/
   ├── train/
   │   ├── broken/
   │   └── whole/
   └── val/
       ├── broken/
       └── whole/
   ```

### Step 4: Model Training
**Training configuration:**
- Model: YOLOv8s-cls (small classification model)
- Epochs: 50
- Batch size: 32
- Image size: 224x224

**Training progress:**
```
Epoch 1: Loss 0.693 → 0.294  (model learning rapidly)
Epoch 1: Validation Accuracy 99.1%
...continued for 50 epochs...
Final: Validation Accuracy 99.8%
```

### Step 5: Model Evaluation
**Final Results:**

| Metric | Value | Meaning |
|--------|-------|---------|
| Top-1 Accuracy | 99.8% | Model correctly identifies broken vs whole 99.8% of the time |
| Inference Speed | 33.3ms | Time to classify one seed image on CPU |

### Step 6: Combined Inference Script (`scripts/run_inference.py`)
Automates the entire two-stage pipeline:

1. Loads both models (detector + classifier)
2. Runs detection to find all seeds
3. Crops each detected seed
4. Classifies each crop as "whole" or "broken"
5. Draws colored bounding boxes
6. Saves annotated results

### Step 7: System Testing
**Test Results:**

| Test Image | Seeds Detected | Result |
|------------|---------------|--------|
| Broken seeds (IMG_7668) | 24 | 24 broken (100% correct) |
| Whole seeds (IMG_7708) | 34 | 34 whole (100% correct) |

**Combined accuracy: 58/58 seeds correctly classified**

---

## Model Files

| Model | Location | Purpose |
|-------|----------|---------|
| Stage 1: Detector | `../best.pt` (root folder) | Finds seeds in images |
| Stage 2: Classifier | `models/wheat_classifier.pt` | Classifies seeds as broken/whole |

---

## Performance Summary

| Component | Accuracy/Performance |
|-----------|---------------------|
| Stage 1: Detection | ~97% mAP50 |
| Stage 2: Classification | 99.8% accuracy |
| Combined Pipeline | 100% on test images |

---

## Hardware Used

- **CPU**: AMD Ryzen 5 7520U with Radeon Graphics
- **GPU**: None (trained on CPU)
- **Training Time**: ~50 epochs
- **Framework**: Ultralytics YOLOv8, PyTorch

---

## Project Status: COMPLETE FOR WHEAT

The wheat defect classification system is fully functional:
- Data collection and processing pipeline established
- Classifier trained with 99.8% accuracy
- Combined inference script ready for use
- System tested and validated

---

## Next Steps (Future Work)

1. **Expand to Other Seeds**: Repeat the process for Paddy, Peas, and Soybean
2. **Add More Defect Categories**: Discolored, shriveled, insect-damaged, moldy, etc.
3. **Mobile Deployment**: Export models for mobile use (ONNX, CoreML, TensorRT)
4. **Real-time Processing**: Optimize for live camera feeds

---

## Scripts Reference

### process_data.py
Processes raw images and videos into training data.
```bash
python scripts/process_data.py
```

### train_classifier.py
Trains the defect classifier on processed data.
```bash
python scripts/train_classifier.py
```

### run_inference.py
Runs the complete two-stage pipeline on new images.
```bash
python scripts/run_inference.py --source image.jpg
python scripts/run_inference.py --source folder/
python scripts/run_inference.py --source video.mp4
```

---

*Documentation generated: February 2026*
*Project: SeedCounterYOLOv8 - Wheat Defect Classification Extension*
