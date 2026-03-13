# Pre-trained Artifacts — ENCASE-FV

All artifacts in this folder are included directly in the repository.
Total size: ~28 MB. No external download required.

## File List

| File | Size | Description |
|:-----|:-----|:------------|
| `cnn_model.pth` | 25.6 MB | Trained FVeinCNN weights — 6,714,848 parameters, 40 epochs, triplet loss (margin=1.0), MMCBNU_6000 enrollment split |
| `mds_params.pkl` | 1.5 MB | Fitted classical MDS model — eigenvectors, eigenvalues, StandardScaler for Nyström out-of-sample projection (256D → 32D) |
| `ckks_context.pkl` | 689 KB | TenSEAL CKKS context — public key, secret key, Galois keys, relin keys (poly_mod=8192, scale=2^40) |
| `pipeline_checkpoint.pkl` | 516 KB | 600 enrollment templates (32D) + 1,200 verification probes + 600 pre-encrypted B64 ciphertexts |
| `projection_seeds.pkl` | 4.6 KB | Per-identity random projection seed store for all 600 identities |
| `cnn_loss_history.json` | < 1 KB | Triplet loss value per training epoch (used to generate the training curve figure) |

## Training Loss Summary (from cnn_loss_history.json)

- Epoch 1  : 0.4633
- Epoch 10 : 0.1789
- Epoch 20 : 0.1273
- Epoch 30 : 0.0953
- Epoch 40 : 0.0978  ← best: 0.0933 (epoch 35)

## Dependency Chain

```
cnn_model.pth
    └─ loaded by: authentication/enrollment.py → embedding extraction

projection_seeds.pkl
    └─ loaded by: feature_extraction/cancelable_transformation.py

mds_params.pkl
    └─ loaded by: feature_extraction/feature_encoding.py

ckks_context.pkl  ◄─────────────────────────────────────────────┐
    └─ loaded by: encryption/homomorphic_encryption.py           │
                                                                  │ matched pair
pipeline_checkpoint.pkl                                           │
    ├─ enrollment_templates  (600 × 32D plaintext)                │
    ├─ verification_probes   (600 × 2 × 32D)                      │
    └─ encrypted_b64         (600 ciphertexts encrypted with ─────┘
                              ckks_context.pkl)

cnn_loss_history.json
    └─ loaded by: experiments/evaluation_metrics.py → training curve plot
```

## Important: ckks_context.pkl and pipeline_checkpoint.pkl are a matched pair

The encrypted templates inside `pipeline_checkpoint.pkl` were produced using
the keys in `ckks_context.pkl`. Both files must be used together.
The code loads them in the correct order automatically.

## GitHub commit note

All files are committed directly to the repository (no Git LFS required).
Total artifact size is ~28 MB, well within GitHub's 100 MB per-file limit.
