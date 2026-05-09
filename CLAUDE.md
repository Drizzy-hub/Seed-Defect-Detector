# Project Context for Claude

## Project: SeedCounterYOLOv8 - Wheat Defect Classification

### What We Built
A two-stage system for detecting wheat seed defects:
- **Stage 1**: Existing detector (`best.pt`) finds seeds in images
- **Stage 2**: New classifier (`wheat_defect_system/models/wheat_classifier.pt`) classifies each seed as "broken" or "whole"

### Project Structure
All wheat defect work is organized in `wheat_defect_system/`:
```
wheat_defect_system/
├── scripts/
│   ├── process_data.py       # Converts HEIC, extracts video frames, crops seeds
│   ├── train_classifier.py   # Trains the defect classifier
│   └── run_inference.py      # Runs both stages on new images
├── data/
│   ├── raw/                  # Original HEIC/MOV files (broken/, whole/)
│   ├── processed/            # Converted JPG images
│   ├── crops/                # Individual seed crops (8,608 total)
│   └── dataset/              # Train/val split
├── models/
│   └── wheat_classifier.pt   # Trained classifier (99.8% accuracy)
├── training_logs/            # Training outputs and visualizations
├── results/                  # Inference output images
└── README.md                 # Full documentation
```

### Current Status
- Classifier trained and working (99.8% accuracy)
- Combined inference script ready
- **Issue identified**: Detector misses seeds that are touching/overlapping
  - Root cause: Detector wasn't trained on touching seeds
  - Quick fix applied: Lowered detection confidence from 0.25 to 0.15, IoU to 0.5

### Pending Tasks
1. Data augmentation - User wants to rotate/flip images to increase training data
2. Consider retraining detector with touching seed examples

### Key Commands
```bash
# Run inference
cd wheat_defect_system
python scripts/run_inference.py --source path/to/image.jpg

# Virtual environment
venv\Scripts\activate
```

### Models
- Detector: `best.pt` (root folder) - finds seeds
- Classifier: `wheat_defect_system/models/wheat_classifier.pt` - broken vs whole

### Training Data Stats
- Broken seed crops: 3,862
- Whole seed crops: 4,746
- Total: 8,608
- Train/Val split: 80/20


##"continue with the wheat defect project"