# =============================================================================
# ENCASE-FV: Encrypted Cancelable Authentication System with Homomorphic
#            Encryption for Finger Vein Authentication
#
# preprocessing/vein_image_preprocessing.py
#
# Loads the MMCBNU_6000 finger vein dataset, verifies its integrity, and
# constructs disjoint enrollment / verification sample lists.
#
# Dataset : MMCBNU_6000
#           https://huggingface.co/datasets/luyu0311/MMCBNU_6000
#           Download and extract so that cfg.DATASET_ROOT points to the
#           top-level "ROIs" directory (containing one sub-folder per person).
# =============================================================================

from pathlib import Path
from config import cfg


def verify_dataset_integrity(root_path, finger_folders, enroll_count, verify_count):
    """
    Walk the MMCBNU_6000 ROI tree, assign a unique integer identity_id to every
    (person, finger) combination, and split images into non-overlapping
    enrollment and verification sets.

    Split policy (fixed for reproducibility):
      - First ``enroll_count``  images  → enrollment
      - Next  ``verify_count``  images  → verification
    No image appears in both splits (asserted below).

    Parameters
    ----------
    root_path      : str  – path to the ROIs root directory.
    finger_folders : list – sub-folder names, e.g. ["L_Fore", "L_Middle", ...].
    enroll_count   : int  – images per identity assigned to enrollment (8).
    verify_count   : int  – images per identity assigned to verification (2).

    Returns
    -------
    enroll_samples : list of (image_path: str, identity_id: int)
    verify_samples : list of (image_path: str, identity_id: int)
    report         : dict with dataset statistics.
    """
    root = Path(root_path)
    enroll_samples, verify_samples = [], []
    identity_id = 0
    missing_fingers, short_fingers = [], []

    persons = sorted([p for p in root.iterdir() if p.is_dir()])
    print(f"[DATASET] Persons found: {len(persons)}")

    for person_dir in persons:
        for finger_name in finger_folders:
            finger_dir = person_dir / finger_name
            if not finger_dir.exists():
                missing_fingers.append(str(finger_dir))
                continue
            images = sorted(list(finger_dir.glob("*.bmp")))
            if len(images) < enroll_count + verify_count:
                short_fingers.append((str(finger_dir), len(images)))
                continue
            for img_path in images[:enroll_count]:
                if img_path.stat().st_size > 0:
                    enroll_samples.append((str(img_path), identity_id))
            for img_path in images[enroll_count : enroll_count + verify_count]:
                if img_path.stat().st_size > 0:
                    verify_samples.append((str(img_path), identity_id))
            identity_id += 1

    total_ids    = identity_id
    enroll_paths = set(p for p, _ in enroll_samples)
    verify_paths  = set(p for p, _ in verify_samples)
    overlap      = enroll_paths & verify_paths

    print(f"\n{'='*55}")
    print("  DATASET INTEGRITY REPORT")
    print(f"{'='*55}")
    print(f"  Total identities         : {total_ids}")
    print(f"  Enrollment samples       : {len(enroll_samples):,}  "
          f"(expected {total_ids * enroll_count:,})")
    print(f"  Verification samples     : {len(verify_samples):,}  "
          f"(expected {total_ids * verify_count:,})")
    print(f"  Enroll / verify overlap  : {len(overlap)}  (must be 0)")
    if missing_fingers:
        print(f"  [WARN] Missing finger dirs : {len(missing_fingers)}")
    if short_fingers:
        print(f"  [WARN] Short finger dirs   : {len(short_fingers)}")

    assert len(overlap) == 0,                                         "DATA LEAKAGE: overlap between enrollment and verification sets!"
    assert len(enroll_samples) == total_ids * enroll_count,           "Unexpected enrollment sample count."
    assert len(verify_samples) == total_ids * verify_count,           "Unexpected verification sample count."
    print("  [OK] All integrity checks passed.")
    print(f"{'='*55}\n")

    report = {
        "total_identities" : total_ids,
        "enroll_samples"   : len(enroll_samples),
        "verify_samples"   : len(verify_samples),
        "missing_fingers"  : missing_fingers,
        "short_fingers"    : short_fingers,
    }
    return enroll_samples, verify_samples, report


if __name__ == "__main__":
    enroll_samples, verify_samples, report = verify_dataset_integrity(
        cfg.DATASET_ROOT, cfg.FINGER_FOLDERS, cfg.ENROLL_COUNT, cfg.VERIFY_COUNT
    )
    print(f"[INFO] NUM_IDENTITIES = {report['total_identities']}")
