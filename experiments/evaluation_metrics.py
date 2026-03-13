# =============================================================================
# ENCASE-FV
# experiments/evaluation_metrics.py
#
# Biometric evaluation metrics: EER, ROC-AUC, FAR, FRR, accuracy, F1, and
# publication-quality figure generation (ROC curve, score distributions,
# confusion matrix, training loss curve, timing bar chart).
# =============================================================================

import json
import os

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server / HPC use
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_curve, auc,
)

from config import cfg


# ---------------------------------------------------------------------------
# EER and threshold
# ---------------------------------------------------------------------------

def compute_eer(genuine_scores: np.ndarray,
                impostor_scores: np.ndarray) -> tuple:
    """
    Compute Equal Error Rate (EER), optimal threshold, and full ROC curve.

    Distances are negated before calling roc_curve() so that lower distance
    corresponds to the genuine class (label = 1).

    Returns
    -------
    eer_val    : float  – EER value in [0, 1].
    threshold  : float  – decision threshold at EER (in original distance units).
    fpr        : np.ndarray
    tpr        : np.ndarray
    roc_auc    : float
    fnr        : np.ndarray  – False Negative Rate = 1 - TPR.
    """
    all_scores = np.concatenate([-genuine_scores, -impostor_scores])
    all_labels = np.array([1] * len(genuine_scores) + [0] * len(impostor_scores))
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    roc_auc_val = auc(fpr, tpr)
    fnr         = 1.0 - tpr
    eer_idx     = np.nanargmin(np.abs(fpr - fnr))
    eer_val     = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    threshold   = float(-thresholds[eer_idx])

    print("\n" + "=" * 55)
    print("  EER RESULTS — EXHAUSTIVE PROTOCOL")
    print("=" * 55)
    print(f"  Genuine pairs     : {len(genuine_scores):,}")
    print(f"  Impostor pairs    : {len(impostor_scores):,}")
    print(f"  EER               : {eer_val * 100:.4f}%")
    print(f"  ROC AUC           : {roc_auc_val:.6f}")
    print(f"  Optimal threshold : {threshold:.6f}")
    print(f"  FAR @ EER         : {fpr[eer_idx] * 100:.4f}%")
    print(f"  FRR @ EER         : {fnr[eer_idx] * 100:.4f}%")
    print("=" * 55)

    return eer_val, threshold, fpr, tpr, roc_auc_val, fnr


def compute_full_metrics(genuine_scores: np.ndarray,
                          impostor_scores: np.ndarray,
                          threshold: float) -> dict:
    """
    Compute accuracy, precision, recall, F1, FAR, FRR, and confusion matrix
    at a given distance threshold.
    """
    labels      = np.array([1] * len(genuine_scores) + [0] * len(impostor_scores))
    scores      = np.concatenate([genuine_scores, impostor_scores])
    predictions = (scores <= threshold).astype(int)

    cm = confusion_matrix(labels, predictions)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy"  : round(float(accuracy_score(labels, predictions)),  6),
        "precision" : round(float(precision_score(labels, predictions, zero_division=0)), 6),
        "recall"    : round(float(recall_score(labels, predictions)),    6),
        "f1"        : round(float(f1_score(labels, predictions)),        6),
        "far"       : round(float(fp / max(fp + tn, 1)),                 6),   # False Acceptance Rate
        "frr"       : round(float(fn / max(fn + tp, 1)),                 6),   # False Rejection Rate
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }

    print("\n" + "=" * 55)
    print("  FULL METRICS")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:<14}: {v}")
    print("=" * 55)

    return metrics, cm


# ---------------------------------------------------------------------------
# Publication-quality figure generation
# ---------------------------------------------------------------------------

def plot_roc_curve(fpr, tpr, roc_auc, eer_val, save_path=None):
    """FAR vs GAR (biometric ROC curve)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr * 100, tpr * 100, "b-", linewidth=2,
            label=f"ENCASE-FV (AUC = {roc_auc:.4f})")
    ax.plot([0, 100], [0, 100], "k--", linewidth=1, label="Chance")
    ax.set_xlabel("False Acceptance Rate (%)", fontsize=12)
    ax.set_ylabel("Genuine Acceptance Rate (%)", fontsize=12)
    ax.set_title("ROC Curve — ENCASE-FV", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] ROC curve saved: {save_path}")
    plt.close(fig)


def plot_score_distributions(genuine_scores, impostor_scores, threshold,
                              save_path=None):
    """Genuine vs impostor score distribution with threshold line."""
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, max(impostor_scores.max(), genuine_scores.max()), 100)
    ax.hist(genuine_scores,  bins=bins, alpha=0.7, color="green",  label="Genuine",  density=True)
    ax.hist(impostor_scores, bins=bins, alpha=0.7, color="red",    label="Impostor", density=True)
    ax.axvline(x=threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.2f}")
    ax.set_xlabel("Squared Euclidean Distance", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Score Distributions — ENCASE-FV", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Score distribution saved: {save_path}")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path=None):
    """Biometric confusion matrix (TP/FP/TN/FN) with paper-style colouring."""
    tn, fp, fn, tp = cm.ravel()
    cm_display = np.array([[tp, fn], [fp, tn]])
    labels     = [["TP", "FN"], ["FP", "TN"]]
    colors_rgb = np.where(
        np.array([[True, False], [False, True]]),
        [[[0.18, 0.55, 0.34, 1.0]]] * 2,   # green for correct cells
        [[[0.85, 0.20, 0.20, 1.0]]] * 2,   # red for error cells
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    for i in range(2):
        for j in range(2):
            colour = "#2e8b57" if labels[i][j] in ("TP", "TN") else "#cc3333"
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=colour))
            ax.text(j + 0.5, 1.5 - i, f"{labels[i][j]} {cm_display[i, j]:,}",
                    ha="center", va="center",
                    fontsize=14, fontweight="bold", color="white")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["Genuine", "Impostor"], fontsize=11)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Predicted Impostor", "Predicted Genuine"], fontsize=11)
    ax.set_title("Confusion Matrix — ENCASE-FV", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Confusion matrix saved: {save_path}")
    plt.close(fig)


def plot_training_loss(history_path=None, save_path=None):
    """Plot CNN triplet training loss curve from saved JSON history."""
    if history_path is None:
        history_path = os.path.join(cfg.SAVE_DIR, "cnn_loss_history.json")
    with open(history_path) as f:
        history = json.load(f)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(history) + 1), history, "b-o", markersize=4, linewidth=1.5)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Triplet Loss", fontsize=12)
    ax.set_title("CNN Training Loss — FVeinCNN (40 epochs, Triplet Loss)", fontsize=13)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Training loss curve saved: {save_path}")
    plt.close(fig)


def plot_timing_breakdown(step_names, genuine_times, impostor_times,
                          save_path=None):
    """
    Horizontal bar chart of per-stage pipeline latency for genuine vs impostor
    verification.
    """
    x     = np.arange(len(step_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(x + width / 2, genuine_times,  width, label="Genuine",  color="#2e8b57", alpha=0.85)
    ax.barh(x - width / 2, impostor_times, width, label="Impostor", color="#cc3333", alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(step_names, fontsize=10)
    ax.set_xlabel("Time (ms)", fontsize=12)
    ax.set_title("Pipeline Timing Breakdown", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Timing chart saved: {save_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Results serialisation
# ---------------------------------------------------------------------------

def save_results_json(metrics: dict, eer_val: float, threshold: float,
                      roc_auc: float, save_path=None):
    """Persist all evaluation results to a JSON file."""
    if save_path is None:
        save_path = os.path.join("results", "results_paper.json")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    results = {
        "eer_percent"  : round(eer_val * 100, 6),
        "roc_auc"      : round(roc_auc, 6),
        "threshold"    : round(threshold, 6),
        **metrics,
    }
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Results saved: {save_path}")
    return results
