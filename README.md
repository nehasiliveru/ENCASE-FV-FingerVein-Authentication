# ENCASE-FV: Encrypted Cancelable Authentication System with Homomorphic Encryption for Finger Vein

## Overview

ENCASE-FV is a privacy-preserving finger vein authentication framework combining:

1. **CNN feature extraction** — 800-D L2-normalised embeddings via a triplet-trained FVeinCNN.
2. **Cancelable biometrics** — per-identity random projection (800-D → 256-D) for revocability.
3. **Dimensionality reduction** — classical metric MDS with Nyström out-of-sample extension (256-D → 32-D).
4. **Homomorphic encryption** — CKKS scheme (TenSEAL) enabling squared-Euclidean matching entirely in the encrypted domain.
5. **Encrypted database** — MongoDB storage of CKKS ciphertexts; local in-memory fallback included.

All authentication decisions are made without decrypting any stored biometric template.

---

## For Reviewers — Quick Start

All pre-trained artifacts are included in `artifacts/` (~28 MB total). No training required.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download MMCBNU_6000 dataset
python dataset/download_dataset.py

# 3. Run evaluation (loads provided artifacts, skips training, ~5 min)
python experiments/run_experiments.py
```

`config.py` has `USE_PRETRAINED_ARTIFACTS = True` by default.

---

## System Architecture

```
Finger Vein Image
      ↓
Preprocessing (60 × 120 grayscale ROI)
      ↓
CNN Feature Extraction  (800-D embedding, triplet loss)
      ↓
Cancelable Transformation  (per-identity random projection → 256-D)
      ↓
Classical MDS  (Nyström, → 32-D)
      ↓
CKKS Homomorphic Encryption  (TenSEAL, poly_mod=8192, scale=2^40)
      ↓
Encrypted Database  (MongoDB / local fallback)
      ↓
Encrypted Matching  (squared Euclidean in ciphertext domain)
      ↓
Authentication Decision  (threshold on decrypted scalar only)
```

---

## Repository Structure

```
ENCASE-FV-FingerVein-Authentication/
│
├── config.py                          # All hyperparameters, paths, USE_PRETRAINED_ARTIFACTS flag
├── requirements.txt
├── README.md
├── .gitattributes
│
├── artifacts/                         # Pre-trained artifacts — all included (~28 MB total)
│   ├── cnn_model.pth                  #   Trained CNN weights          (25.6 MB)
│   ├── ckks_context.pkl               #   CKKS encryption context       (689 KB)
│   ├── pipeline_checkpoint.pkl        #   Templates + ciphertexts        (516 KB)
│   ├── mds_params.pkl                 #   Fitted MDS model               (1.5 MB)
│   ├── projection_seeds.pkl           #   RP seed store                  (4.6 KB)
│   ├── cnn_loss_history.json          #   Training loss per epoch         (<1 KB)
│   └── README_artifacts.md
│
├── dataset/
│   ├── README_dataset.md              # Dataset description, split details, citation
│   ├── download_dataset.py            # Auto-download from Hugging Face
│   └── dataset_source_links.txt
│
├── preprocessing/
│   └── vein_image_preprocessing.py   # Dataset loader + integrity check
│
├── feature_extraction/
│   ├── vein_feature_extraction.py    # FVeinCNN architecture, triplet training, batch extractor
│   ├── cancelable_transformation.py  # Per-identity random projection (SHA-256, QR-orthonormal)
│   └── feature_encoding.py           # Classical MDS — fit + Nyström out-of-sample transform
│
├── encryption/
│   ├── homomorphic_encryption.py     # CKKS context management, encrypt/decrypt utilities
│   └── encrypted_matching.py        # TemplateDatabase (MongoDB or local fallback)
│
├── authentication/
│   ├── enrollment.py                 # Load artifacts OR run full pipeline (controlled by config)
│   └── verification.py              # Single-image demo + exhaustive genuine/impostor scoring
│
├── experiments/
│   ├── evaluation_metrics.py         # EER, ROC-AUC, confusion matrix, publication figures
│   └── run_experiments.py            # Single entry-point for all experiments
│
├── results/
│   ├── README_results.md             # Expected results + timing breakdown
│   ├── accuracy_results.csv          # Pre-filled with reported metrics
│   └── plots/                        # Generated figures saved here
│
└── docs/
    ├── reproduction_steps.md         # Step-by-step reviewer instructions
    └── ckks_portability_note.md      # Explanation of CKKS context sharing
```

---

## Dataset

**MMCBNU_6000** — 100 persons × 6 fingers × 10 images = 6,000 finger vein ROI images.

- Download: <https://huggingface.co/datasets/luyu0311/MMCBNU_6000>
- Split: **8 images/identity → enrollment**, **2 images/identity → verification**
- 600 genuine pairs; 718,800 impostor pairs.

---

## Installation

```bash
pip install -r requirements.txt
```

Tested: Python 3.10, PyTorch 2.0.1, TenSEAL 0.3.14, CUDA 11.7 (GPU optional).

---

## Two Modes

### Reviewer Mode (default)
Loads provided artifacts, skips training, runs evaluation only.
```python
# config.py
USE_PRETRAINED_ARTIFACTS = True   # default
```
```bash
python experiments/run_experiments.py   # ~5 min on CPU
```

### Retrain from Scratch
Retrains CNN, re-runs enrollment pipeline, re-encrypts templates.
```python
# config.py
USE_PRETRAINED_ARTIFACTS = False
```
```bash
python experiments/run_experiments.py   # ~45 min on GPU / ~90 min on CPU
```

---

## Expected Results

| Metric | Value |
|:-------|:------|
| EER | ~0.0004 % |
| ROC AUC | 1.000000 |
| Accuracy | ~1.0 |
| FAR @ EER | ~0.0008 % |
| FRR @ EER | ~0.0000 % |
| Genuine pairs | 1,200 |
| Impostor pairs | 718,800 |
| Separation ratio | ~52× |

---

## Citation

```
Kancharapu R. et al.
ENCASE-FV: Encrypted Cancelable Authentication System with Homomorphic
Encryption for Finger Vein Authentication.
Pattern Analysis and Applications (under review).
```
