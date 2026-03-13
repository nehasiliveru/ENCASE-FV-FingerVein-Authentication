# =============================================================================
# ENCASE-FV: Encrypted Cancelable Authentication System with Homomorphic
#            Encryption for Finger Vein Authentication
#
# experiments/run_experiments.py — Main experiment runner
#
# ── FOR REVIEWERS ────────────────────────────────────────────────────────────
#
# MODE 1 — REVIEWER MODE  (USE_PRETRAINED_ARTIFACTS = True, DEFAULT)
#   Loads provided artifacts → skips training → runs evaluation only.
#   Runtime: ~5 minutes (CPU).
#   Command: python experiments/run_experiments.py
#
# MODE 2 — TRAINING MODE  (USE_PRETRAINED_ARTIFACTS = False)
#   Retrains CNN (40 epochs) → re-runs enrollment → re-encrypts templates.
#   Runtime: ~45 min (GPU) / ~90 min (CPU).
#   Set USE_PRETRAINED_ARTIFACTS = False in config.py, then run above command.
#
# Evaluation protocols (matching the paper exactly):
#   A. Standard verification protocol — 600 genuine + 600 impostor pairs
#      (Probe 0 vs. correct template = genuine;
#       Probe 1 vs. random wrong template = impostor)
#   B. Exhaustive all-pairs protocol  — all genuine + all impostor combinations
#
# Dataset: MMCBNU_6000
#          https://huggingface.co/datasets/luyu0311/MMCBNU_6000
# =============================================================================

import os, sys, random, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import cfg
from preprocessing.vein_image_preprocessing  import verify_dataset_integrity
from authentication.enrollment               import load_or_run_enrollment
from authentication.verification             import compute_exhaustive_scores
from experiments.evaluation_metrics         import (
    compute_eer, compute_full_metrics,
    plot_roc_curve, plot_score_distributions,
    plot_confusion_matrix, plot_training_loss,
    save_results_json,
)

# ---------------------------------------------------------------------------
# Startup banner
# ---------------------------------------------------------------------------
print("=" * 62)
print("  ENCASE-FV — Experiment Runner")
print("=" * 62)
print(f"  Mode     : {'REVIEWER (pre-trained artifacts)' if cfg.USE_PRETRAINED_ARTIFACTS else 'TRAINING (from scratch)'}")
print(f"  Device   : {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
try:
    import tenseal; print(f"  TenSEAL  : {tenseal.__version__}")
except Exception: print("  TenSEAL  : NOT FOUND — run: pip install tenseal>=0.3.14")
print(f"  Artifacts: {os.path.abspath(cfg.SAVE_DIR)}")
print("=" * 62)

os.makedirs("results/plots", exist_ok=True)


# =============================================================================
# PHASE 1 — Dataset integrity check
# =============================================================================
print("\n[PHASE 1] Dataset Integrity Check")
print("-" * 40)
enroll_samples, verify_samples, report = verify_dataset_integrity(
    cfg.DATASET_ROOT, cfg.FINGER_FOLDERS, cfg.ENROLL_COUNT, cfg.VERIFY_COUNT
)
NUM_IDENTITIES = report["total_identities"]   # 600


# =============================================================================
# PHASE 2+3 — Load artifacts OR train + enroll
# =============================================================================
print(f"\n[PHASE 2+3] {'Loading Pre-trained Artifacts' if cfg.USE_PRETRAINED_ARTIFACTS else 'Training + Enrollment Pipeline'}")
print("-" * 40)

(enrollment_templates, verification_probes, identity_ids_sorted,
 ckks_ctx, db, projector, mds, cnn_model) = load_or_run_enrollment(
    enroll_samples, verify_samples
)


# =============================================================================
# PHASE 4A — STANDARD VERIFICATION PROTOCOL  (matches paper Table 3)
#
# Protocol (following Hammad et al. [1]):
#   For each of the 600 identities:
#     Genuine  pair: Probe 0  vs. correct enrolled template
#     Impostor pair: Probe 1  vs. a randomly selected WRONG template
#   → 600 genuine + 600 impostor = 1,200 total pairs
# =============================================================================
print("\n[PHASE 4A] Standard Verification Protocol")
print(f"           600 genuine + 600 impostor pairs")
print("-" * 40)

random.seed(cfg.SEED)   # fix seed for reproducible impostor selection

template_matrix = np.array(
    [enrollment_templates[iid] for iid in identity_ids_sorted], dtype=np.float64
)
id_to_idx = {iid: i for i, iid in enumerate(identity_ids_sorted)}

std_genuine_scores  = []
std_impostor_scores = []

for true_id in identity_ids_sorted:
    true_idx  = id_to_idx[true_id]
    probes    = verification_probes[true_id]  # list of 2 probe vectors

    # Genuine: Probe 0 vs. correct template
    probe_g = probes[0].astype(np.float64)
    std_genuine_scores.append(
        float(np.sum((enrollment_templates[true_id] - probe_g) ** 2))
    )

    # Impostor: Probe 1 vs. a randomly chosen DIFFERENT identity's template
    other_ids = [iid for iid in identity_ids_sorted if iid != true_id]
    impostor_id = random.choice(other_ids)
    probe_i = probes[1].astype(np.float64)
    std_impostor_scores.append(
        float(np.sum((enrollment_templates[impostor_id] - probe_i) ** 2))
    )

std_genuine_scores  = np.array(std_genuine_scores)
std_impostor_scores = np.array(std_impostor_scores)

print(f"  Genuine  : n={len(std_genuine_scores):,}  mean={std_genuine_scores.mean():.4f}")
print(f"  Impostor : n={len(std_impostor_scores):,}  mean={std_impostor_scores.mean():.4f}")

# Metrics (standard protocol)
eer_std, threshold_std, fpr_std, tpr_std, auc_std, fnr_std = compute_eer(
    std_genuine_scores, std_impostor_scores
)
metrics_std, cm_std = compute_full_metrics(
    std_genuine_scores, std_impostor_scores, threshold_std
)

# Figures for standard protocol
plot_roc_curve(fpr_std, tpr_std, auc_std, eer_std,
               save_path="results/plots/roc_curve_standard.png")
plot_score_distributions(std_genuine_scores, std_impostor_scores, threshold_std,
                         save_path="results/plots/score_distributions_standard.png")
plot_confusion_matrix(cm_std,
                      save_path="results/plots/confusion_matrix_standard.png")


# =============================================================================
# PHASE 4B — EXHAUSTIVE ALL-PAIRS PROTOCOL  (matches paper Section 1 / 4.3)
#
# Every verification probe is compared against ALL 600 templates:
#   Genuine  pairs: probe vs. its own template  (1,200 genuine)
#   Impostor pairs: probe vs. every other template  (1,200 × 599 = 718,800)
# =============================================================================
print("\n[PHASE 4B] Exhaustive All-Pairs Protocol")
print(f"           {NUM_IDENTITIES * cfg.VERIFY_COUNT:,} genuine  +  "
      f"{NUM_IDENTITIES * cfg.VERIFY_COUNT * (NUM_IDENTITIES - 1):,} impostor pairs")
print("-" * 40)

exh_genuine_scores, exh_impostor_scores = compute_exhaustive_scores(
    enrollment_templates, verification_probes,
    identity_ids_sorted, template_matrix, id_to_idx,
)
print(f"  Genuine  : n={len(exh_genuine_scores):,}  mean={exh_genuine_scores.mean():.4f}")
print(f"  Impostor : n={len(exh_impostor_scores):,}  mean={exh_impostor_scores.mean():.4f}")
print(f"  Separation ratio: {exh_impostor_scores.mean()/max(exh_genuine_scores.mean(),1e-9):.2f}x")

# Metrics (exhaustive protocol)
eer_exh, threshold_exh, fpr_exh, tpr_exh, auc_exh, fnr_exh = compute_eer(
    exh_genuine_scores, exh_impostor_scores
)
metrics_exh, cm_exh = compute_full_metrics(
    exh_genuine_scores, exh_impostor_scores, threshold_exh
)

# Figures for exhaustive protocol
plot_roc_curve(fpr_exh, tpr_exh, auc_exh, eer_exh,
               save_path="results/plots/roc_curve_exhaustive.png")
plot_score_distributions(exh_genuine_scores, exh_impostor_scores, threshold_exh,
                         save_path="results/plots/score_distributions_exhaustive.png")
plot_confusion_matrix(cm_exh,
                      save_path="results/plots/confusion_matrix_exhaustive.png")


# =============================================================================
# PHASE 5 — Training loss curve
# =============================================================================
print("\n[PHASE 5] Training Curve")
print("-" * 40)
loss_path = os.path.join(cfg.SAVE_DIR, "cnn_loss_history.json")
if os.path.exists(loss_path):
    plot_training_loss(history_path=loss_path,
                       save_path="results/plots/training_loss.png")
else:
    print(f"  [SKIP] {loss_path} not found.")


# =============================================================================
# PHASE 6 — Save combined results JSON
# =============================================================================
print("\n[PHASE 6] Saving Results")
print("-" * 40)

import json
combined = {
    "standard_protocol": {
        "genuine_pairs"     : int(len(std_genuine_scores)),
        "impostor_pairs"    : int(len(std_impostor_scores)),
        "eer_percent"       : round(float(eer_std) * 100, 6),
        "roc_auc"           : round(float(auc_std), 6),
        "threshold"         : round(float(threshold_std), 6),
        "mean_genuine_dist" : round(float(std_genuine_scores.mean()), 4),
        "mean_impostor_dist": round(float(std_impostor_scores.mean()), 4),
        **{k: v for k, v in metrics_std.items()},
    },
    "exhaustive_protocol": {
        "genuine_pairs"     : int(len(exh_genuine_scores)),
        "impostor_pairs"    : int(len(exh_impostor_scores)),
        "eer_percent"       : round(float(eer_exh) * 100, 6),
        "roc_auc"           : round(float(auc_exh), 6),
        "threshold"         : round(float(threshold_exh), 6),
        "mean_genuine_dist" : round(float(exh_genuine_scores.mean()), 4),
        "mean_impostor_dist": round(float(exh_impostor_scores.mean()), 4),
        **{k: v for k, v in metrics_exh.items()},
    },
    "expected_values_from_paper": {
        "standard_eer_percent"   : 0.0,
        "standard_roc_auc"       : 1.0,
        "standard_d_prime"       : 5.5225,
        "standard_threshold"     : 44.87,
        "exhaustive_eer_percent" : 0.0026,
        "exhaustive_roc_auc"     : 1.0,
        "exhaustive_d_prime"     : 5.73,
    }
}

os.makedirs("results", exist_ok=True)
with open("results/results_paper.json", "w") as f:
    json.dump(combined, f, indent=2)
print("  Saved: results/results_paper.json")

print("\n" + "=" * 62)
print("  ALL PHASES COMPLETE")
print("=" * 62)
print("  Standard protocol  → results/plots/*_standard.png")
print("  Exhaustive protocol→ results/plots/*_exhaustive.png")
print("  Training curve     → results/plots/training_loss.png")
print("  All metrics        → results/results_paper.json")
