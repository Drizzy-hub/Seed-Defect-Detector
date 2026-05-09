"""
Zips training crops and the existing model for upload to Google Drive / Colab.

Creates two files in wheat_defect_system/:
  colab_crops.zip        — all broken/ and whole/ crops (~31k images)
  wheat_classifier.zip   — the existing model to fine-tune from

Run from wheat_defect_system folder:
    python scripts/zip_for_colab.py
"""

import zipfile
from pathlib import Path

SYSTEM_DIR        = Path(__file__).parent.parent
CROPS_DIR         = SYSTEM_DIR / "data" / "crops"
LIGHTNING_CROPS   = SYSTEM_DIR / "data" / "lightning_crops"
MODEL_PATH        = SYSTEM_DIR / "models" / "wheat_classifier.pt"

def zip_crops():
    out = SYSTEM_DIR / "colab_crops.zip"
    print(f"Zipping crops -> {out.name} ...")
    total = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        sources = [CROPS_DIR]
        if LIGHTNING_CROPS.exists():
            sources.append(LIGHTNING_CROPS)
        for source in sources:
            tag = source.name
            for label in ("broken", "whole"):
                folder = source / label
                if not folder.exists():
                    continue
                files = list(folder.glob("*.jpg"))
                print(f"  {tag}/{label}: {len(files)} files")
                for f in files:
                    zf.write(f, arcname=f"crops/{label}/{tag}_{f.name}")
                    total += 1
    size_mb = out.stat().st_size / 1_048_576
    print(f"  Done — {total} files, {size_mb:.1f} MB -> {out}")

def zip_model():
    out = SYSTEM_DIR / "wheat_classifier.zip"
    print(f"\nZipping model -> {out.name} ...")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(MODEL_PATH, arcname="wheat_classifier.pt")
    size_mb = out.stat().st_size / 1_048_576
    print(f"  Done — {size_mb:.1f} MB -> {out}")

if __name__ == "__main__":
    zip_crops()
    zip_model()
    print("\nNext steps:")
    print("  1. Upload colab_crops.zip and wheat_classifier.zip to Google Drive")
    print("  2. Open wheat_defect_colab.ipynb in Google Colab")
    print("  3. Runtime -> Change runtime type -> T4 GPU")
    print("  4. Run all cells")
    print("  5. Download wheat_classifier_android.pt when done")
