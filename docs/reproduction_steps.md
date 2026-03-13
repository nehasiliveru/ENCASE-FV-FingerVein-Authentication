# Reproduction Steps — ENCASE-FV

This submission contains all the pre-trained artifacts in `artifacts/`.
All the metrics reported can be reproduced by a reviewer afterwards in less than 5 minutes, without retraining.

---

## Quick Start (Reviewer Mode — Recommended)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
python dataset/download_dataset.py

# 3. Run evaluation (loads provided artifacts, skips training)
python experiments/run_experiments.py
```

`config.py` has `USE_PRETRAINED_ARTIFACTS = True` by default.
This loads the given `artifacts/` files and directly proceeds into evaluating them.

---

## Provided Artifacts

| File | Size | Description |
|:-----|:-----|:------------|
| `artifacts/cnn_model.pth` | ~26 MB | Trained FVeinCNN weights (6.7M params, 25 epochs, triplet loss) |
| `artifacts/projection_seeds.pkl` | ~30 KB | Per-identity random projection seed store (600 identities) |
| `artifacts/mds_params.pkl` | ~3 MB | Fitted classical MDS model (256D → 32D, Nyström extension) |
| `artifacts/ckks_context.pkl` | ~1 MB | CKKS encryption context (poly_mod=8192, scale=2^40) |
| `artifacts/pipeline_checkpoint.pkl` | ~5 MB | 600 enrollment templates (32D) + 1,200 verification probes |
| `artifacts/cnn_loss_history.json` | ~1 KB | Training loss per epoch (for Fig. training curve) |

**Note on the CKKS context:** 
The `ckks_context.pkl` contains the public key, secret key, Galois keys, and relinearisation keys used to encrypt the given templates. Loading this exact file is what allows decryption to work correctly without re-encrypting. This is why sharing the context file with the code is the correct approach for reproducible HE-based research.

---

## Full Retrain from Scratch (Optional)

To verify the pipeline end-to-end by retraining:

```python
# In config.py, change:
USE_PRETRAINED_ARTIFACTS = False
```

Then:
```bash
python experiments/run_experiments.py
```

This will retrain the CNN (~25 min on T4 GPU), re-run enrollment, create a
fresh CKKS context, re-encrypt all 600 templates, and reproduce all metrics.
Existing files in `artifacts/` will be overwritten.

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

---

## What Each Module Does

| Module | Role |
|:-------|:-----|
| `config.py` | All hyperparameters, paths, and the `USE_PRETRAINED_ARTIFACTS` flag |
| `preprocessing/vein_image_preprocessing.py` | Dataset loading, integrity check, train/test split |
| `feature_extraction/vein_feature_extraction.py` | FVeinCNN architecture, triplet training, batch embedding extraction |
| `feature_extraction/cancelable_transformation.py` | Per-identity random projection (SHA-256 seeded, QR-orthonormal) |
| `feature_extraction/feature_encoding.py` | Classical MDS fit + Nyström out-of-sample transform |
| `encryption/homomorphic_encryption.py` | CKKS context management, encrypt/decrypt utilities |
| `encryption/encrypted_matching.py` | Template database (MongoDB or local fallback) |
| `authentication/enrollment.py` | **Entry point for Phase 2+3:** load artifacts OR train + enroll |
| `authentication/verification.py` | Single-image demo + exhaustive genuine/impostor scoring |
| `experiments/evaluation_metrics.py` | EER, ROC-AUC, confusion matrix, all publication figures |
| `experiments/run_experiments.py` | **Single command to run everything** |
