# Results — ENCASE-FV

All figures below are taken directly from the paper (Tables 3, 4, and Section 4).
Run `python experiments/run_experiments.py` to regenerate them.

---

## Standard Verification Protocol (Table 3)

Protocol: 600 identities × 2 verification probes.
- Probe 0 vs. correct template → **genuine pair** (600 total)
- Probe 1 vs. randomly selected wrong template → **impostor pair** (600 total)
- Total pairs: **1,200**

| Metric | Value |
|:-------|:------|
| Accuracy | 100 % |
| Precision | 100 % |
| Recall / TAR | 100 % |
| Specificity | 100 % |
| F1-Score | 100 % |
| FAR | 0 % |
| FRR | 0 % |
| EER | 0 % |
| ROC AUC | 1.0000 |
| d′ (d-prime) | 5.5225 |
| TP / TN / FP / FN | 600 / 600 / 0 / 0 |

Score distributions (Section 4.2):
- Mean genuine distance : **2.79**
- Mean impostor distance : **141.77**
- EER-optimal threshold : **44.87**

---

## Exhaustive All-Pairs Evaluation (Section 1, Contribution 4)

Covers the full identity space beyond the standard protocol.

| Metric | Value |
|:-------|:------|
| EER | 0.0026 % |
| ROC AUC | 1.0000 |
| d′ (d-prime) | 5.73 |

---

## Plaintext vs. CKKS Encrypted Matching (Table 4)

Both conditions use identical preprocessing (CNN → RP → MDS),
the same 600G + 600I evaluation protocol, and squared Euclidean distance.

| Mode | Accuracy | EER | FAR | FRR | AUC | Duration (s) | Privacy |
|:-----|:---------|:----|:----|:----|:----|:-------------|:--------|
| Without CKKS (plaintext) | 100 % | 0 % | 0 % | 0 % | 1.0 | 0.143 | No |
| With CKKS (encrypted) | 100 % | 0 % | 0 % | 0 % | 1.0 | 18.665 | Yes |

Storage per identity:
- Plaintext template : **0.25 KB** (32 × float32)
- CKKS ciphertext : **326 KB** (~1,307× expansion)

---

## CNN Training (Section 4.1, Fig. 3)

- Architecture : Conv(1→32→64→128→256) + BN + ReLU + MaxPool, FC(1024→800)
- Training : 40 epochs, triplet loss (margin=1.0), Adam, LR=1e-3
- Best loss : **0.0934** at epoch 35
- Final loss : **0.0981** at epoch 40
- Total params : 6,714,848

---

## Comparison with Base Reference (Table 5)

| Method | Dataset | EER (%) | Accuracy (%) | Encrypted Matching |
|:-------|:--------|:--------|:-------------|:-------------------|
| Hammad et al. [1] (no cancelable) | FV-USM | 4.37 | 95.25 | No |
| Hammad et al. [1] (cancelable MDS+CNN) | FV-USM/HKPU | 2.28 / 0 | 97.71 / 100 | No |
| **ENCASE-FV (ours)** | **MMCBNU** | **0** | **100** | **Yes (CKKS)** |

---

## CKKS Parameters

| Parameter | Value | Notes |
|:----------|:------|:------|
| Scheme | CKKS (TenSEAL) | Approximate HE for real-valued vectors |
| poly_modulus_degree | 8192 | 128-bit classical security |
| coeff_mod_bits | [60, 40, 40, 60] | 1 multiplication level for squared distance |
| global_scale | 2^40 | ~40 bits precision |
| Approx. error bound | < 1×10⁻³ | Negligible vs. threshold of 44.87 |
| Template dimension | 32 | Fits in single CKKS ciphertext slot |

---

## Generated Files (after running run_experiments.py)

| File | Description |
|:-----|:------------|
| `results_paper.json` | All metrics as JSON |
| `plots/roc_curve.png` | FAR vs GAR ROC curve |
| `plots/score_distributions.png` | Genuine vs impostor distance distributions |
| `plots/confusion_matrix.png` | TP/FP/TN/FN confusion matrix (Fig. 4 in paper) |
| `plots/training_loss.png` | CNN triplet loss over 40 epochs (Fig. 3 in paper) |
