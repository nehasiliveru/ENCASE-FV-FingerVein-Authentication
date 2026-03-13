# =============================================================================
# ENCASE-FV
# dataset/download_dataset.py
#
# Downloads the MMCBNU_6000 finger vein dataset from Hugging Face and
# extracts the ROI images into the directory expected by config.py.
#
# Usage
# -----
#   pip install datasets huggingface_hub
#   python dataset/download_dataset.py
# =============================================================================

import os
import shutil
import sys

# ---------------------------------------------------------------------------
# Attempt to import Hugging Face datasets library
# ---------------------------------------------------------------------------
try:
    from datasets import load_dataset
except ImportError:
    print("[ERROR] The 'datasets' library is not installed.")
    print("        Run: pip install datasets huggingface_hub")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_ID   = "luyu0311/MMCBNU_6000"
TARGET_DIR   = "data/ROIs"           # must match cfg.DATASET_ROOT
SPLIT        = "train"               # MMCBNU_6000 is provided as a single split

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_mmcbnu(dataset_id: str, target_dir: str, split: str = "train") -> None:
    """
    Download MMCBNU_6000 from Hugging Face and save the ROI images to target_dir.

    The dataset contains image files stored as PIL-compatible objects in the
    'image' column, along with metadata columns for subject ID and finger type.
    Images are saved as BMP files matching the expected folder structure:
        target_dir/<subject_id>/<finger_type>/<filename>.bmp

    Parameters
    ----------
    dataset_id : str  – Hugging Face dataset identifier.
    target_dir : str  – local destination for the ROI folder.
    split      : str  – dataset split to download (default: "train").
    """
    print(f"[INFO] Downloading '{dataset_id}' from Hugging Face...")
    ds = load_dataset(dataset_id, split=split)
    print(f"[INFO] Downloaded {len(ds):,} samples.")

    os.makedirs(target_dir, exist_ok=True)
    saved = 0

    for sample in ds:
        # Expected columns: 'image', 'subject_id', 'finger', 'index'
        # Column names may differ — adjust the keys below if needed.
        subject_id  = str(sample.get("subject_id",  sample.get("subject", "unknown"))).zfill(3)
        finger_type = str(sample.get("finger_type", sample.get("finger",  "unknown")))
        img_index   = str(sample.get("index",        saved)).zfill(2)
        img         = sample.get("image")

        subject_dir = os.path.join(target_dir, subject_id, finger_type)
        os.makedirs(subject_dir, exist_ok=True)

        filename    = f"{subject_id}_{finger_type}_{img_index}.bmp"
        out_path    = os.path.join(subject_dir, filename)

        if img is not None and not os.path.exists(out_path):
            img.save(out_path)
            saved += 1

    print(f"[OK] Saved {saved:,} images to '{target_dir}'.")
    _verify_structure(target_dir)


def _verify_structure(target_dir: str) -> None:
    """Quick structural check after download."""
    persons = [p for p in os.listdir(target_dir)
               if os.path.isdir(os.path.join(target_dir, p))]
    print(f"[CHECK] Person folders found: {len(persons)}")
    if len(persons) < 100:
        print(f"  [WARN] Expected 100 person folders, found {len(persons)}.")
        print("         The dataset may have a different column schema.")
        print("         Please inspect dataset/download_dataset.py and adjust column names.")
    else:
        print("[OK] Dataset structure looks correct.")
    print(f"[INFO] Dataset ready at: {os.path.abspath(target_dir)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    download_mmcbnu(DATASET_ID, TARGET_DIR, SPLIT)
    print("\nNext step: run the full pipeline with:")
    print("  python experiments/run_experiments.py")
