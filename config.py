# =============================================================================
# ENCASE-FV: Encrypted Cancelable Authentication System with Homomorphic
#            Encryption for Finger Vein Authentication
#
# config.py — Central configuration.
#
# ── FOR REVIEWERS ────────────────────────────────────────────────────────────
# All pre-trained artifacts are provided in the artifacts/ folder.
# Set USE_PRETRAINED_ARTIFACTS = True  (default) to skip training and load them.
# Set USE_PRETRAINED_ARTIFACTS = False to retrain everything from scratch.
#
# Dataset : MMCBNU_6000
#           https://huggingface.co/datasets/luyu0311/MMCBNU_6000
# =============================================================================

import os, random
import numpy as np
import torch


class Config:

    # ── Reviewer mode ───────────────────────────────────────────────────────
    # True  → load pre-trained artifacts (CNN, MDS, CKKS context, checkpoint)
    #         and skip directly to evaluation. Recommended for reviewers.
    # False → retrain CNN and re-run enrollment pipeline from scratch.
    USE_PRETRAINED_ARTIFACTS = True

    # ── Dataset ─────────────────────────────────────────────────────────────
    DATASET_ROOT      = "data/ROIs"
    FINGER_FOLDERS    = ["L_Fore", "L_Middle", "L_Ring",
                         "R_Fore", "R_Middle", "R_Ring"]
    IMAGES_PER_FINGER = 10
    ENROLL_COUNT      = 8    # LOCKED — never change
    VERIFY_COUNT      = 2    # LOCKED — never change
    IMG_HEIGHT        = 60
    IMG_WIDTH         = 120

    # ── CNN ──────────────────────────────────────────────────────────────────
    EMBEDDING_DIM     = 800
    CNN_EPOCHS        = 40
    CNN_LR            = 1e-3
    CNN_WEIGHT_DECAY  = 1e-4
    CNN_BATCH_SIZE    = 64
    TRIPLET_MARGIN    = 1.0
    STEP_LR_STEP      = 20
    STEP_LR_GAMMA     = 0.5
    GRAD_CLIP         = 1.0

    # ── Cancelable transformation — random projection ────────────────────────
    RP_INPUT_DIM      = 800
    RP_OUTPUT_DIM     = 256

    # ── Dimensionality reduction — classical MDS ────────────────────────────
    MDS_DIMS          = 32

    # ── Homomorphic encryption — CKKS (TenSEAL) ────────────────────────────
    POLY_MOD_DEGREE   = 8192
    COEFF_MOD_BITS    = [60, 40, 40, 60]
    GLOBAL_SCALE      = 2 ** 40

    # ── Artifact paths (pre-trained files provided in artifacts/) ────────────
    SAVE_DIR          = "artifacts"
    CNN_MODEL_PATH    = "artifacts/cnn_model.pth"
    MDS_PARAMS_PATH   = "artifacts/mds_params.pkl"
    SEED_STORE_PATH   = "artifacts/projection_seeds.pkl"
    CKKS_CTX_PATH     = "artifacts/ckks_context.pkl"
    CHECKPOINT_PATH   = "artifacts/pipeline_checkpoint.pkl"

    # ── MongoDB — set MONGO_URL env var to enable; leave empty for local mode ─
    MONGO_URL         = os.environ.get("MONGO_URL", "")
    MONGO_DB          = "FinAuthc1"
    MONGO_COLLECTION  = "encrypted_templates"

    # ── Reproducibility ──────────────────────────────────────────────────────
    SEED = 42


cfg = Config()
os.makedirs(cfg.SAVE_DIR, exist_ok=True)
random.seed(cfg.SEED)
np.random.seed(cfg.SEED)
torch.manual_seed(cfg.SEED)
