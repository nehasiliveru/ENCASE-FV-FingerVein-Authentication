# =============================================================================
# ENCASE-FV
# authentication/enrollment.py
#
# Two modes controlled by cfg.USE_PRETRAINED_ARTIFACTS:
#
#   REVIEWER MODE  (USE_PRETRAINED_ARTIFACTS = True)
#   ─────────────────────────────────────────────────
#   Loads the provided pre-trained artifacts directly:
#     artifacts/cnn_model.pth
#     artifacts/projection_seeds.pkl
#     artifacts/mds_params.pkl
#     artifacts/ckks_context.pkl          ← same context used to encrypt
#     artifacts/pipeline_checkpoint.pkl   ← enrollment templates + probes
#   Reviewer can skip to evaluation immediately.
#
#   TRAINING MODE  (USE_PRETRAINED_ARTIFACTS = False)
#   ─────────────────────────────────────────────────
#   Trains CNN from scratch, re-runs the full enrollment pipeline,
#   and saves new artifacts overwriting the provided ones.
# =============================================================================

import os, pickle
import numpy as np
import torch

from config import cfg
from feature_extraction.vein_feature_extraction   import (
    FVeinCNN, train_cnn, extract_all_embeddings,
)
from feature_extraction.cancelable_transformation import RandomProjector, apply_rp_to_all
from feature_extraction.feature_encoding          import (
    ClassicalMDS, compute_enrollment_templates, compute_verification_mds,
)
from encryption.homomorphic_encryption            import (
    get_or_create_ckks_context, verify_ckks_roundtrip,
)
from encryption.encrypted_matching                import TemplateDatabase

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def load_or_run_enrollment(enroll_samples, verify_samples):
    """
    Return (enrollment_templates, verification_probes, identity_ids_sorted,
            ckks_ctx, db, projector, mds, cnn_model).

    If cfg.USE_PRETRAINED_ARTIFACTS is True, all artifacts are loaded from disk.
    Otherwise the full pipeline is executed and artifacts are saved.
    """
    if cfg.USE_PRETRAINED_ARTIFACTS:
        return _load_pretrained_artifacts()
    else:
        return _run_full_enrollment(enroll_samples, verify_samples)


# ---------------------------------------------------------------------------
# Reviewer path — load everything from provided artifacts/
# ---------------------------------------------------------------------------

def _load_pretrained_artifacts():
    """
    Load all pre-trained artifacts supplied with the code submission.
    No training or feature extraction is performed.
    """
    _check_artifacts_exist()

    # CNN
    cnn_model = FVeinCNN(cfg.EMBEDDING_DIM).to(device)
    cnn_model.load_state_dict(torch.load(cfg.CNN_MODEL_PATH, map_location=device))
    for p in cnn_model.parameters(): p.requires_grad = False
    cnn_model.eval()
    print(f"[OK] CNN loaded from {cfg.CNN_MODEL_PATH}  "
          f"({sum(p.numel() for p in cnn_model.parameters()):,} params)")

    # Random projector
    projector = RandomProjector(cfg.RP_INPUT_DIM, cfg.RP_OUTPUT_DIM, cfg.SEED)
    projector.load(cfg.SEED_STORE_PATH)

    # MDS model
    mds = ClassicalMDS(n_components=cfg.MDS_DIMS)
    mds.load(cfg.MDS_PARAMS_PATH)

    # CKKS context — load the SAME context used to encrypt the provided templates.
    # Do NOT call get_or_create_ckks_context() here; that would create a new
    # context whose keys cannot decrypt the provided ciphertexts.
    from encryption.homomorphic_encryption import load_ckks_context
    ckks_ctx = load_ckks_context(cfg.CKKS_CTX_PATH)
    verify_ckks_roundtrip(ckks_ctx, dims=cfg.MDS_DIMS)

    # Pipeline checkpoint (enrollment templates + verification probes)
    with open(cfg.CHECKPOINT_PATH, "rb") as f:
        ckpt = pickle.load(f)
    enrollment_templates = ckpt["enrollment_templates"]
    verification_probes  = ckpt["verification_probes"]
    identity_ids_sorted  = ckpt["identity_ids_sorted"]
    print(f"[OK] Checkpoint loaded: {len(identity_ids_sorted)} identities, "
          f"{sum(len(v) for v in verification_probes.values())} probes")

    # Template database — populate from checkpoint (no re-encryption needed)
    db = TemplateDatabase(cfg)
    from encryption.homomorphic_encryption import (
        encrypt_vector, serialize_ciphertext,
    )
    # Load already-encrypted templates into local store from checkpoint if available,
    # otherwise re-encrypt from the loaded templates using the provided context.
    if "encrypted_b64" in ckpt:
        for iid, enc_b64 in ckpt["encrypted_b64"].items():
            db._local_store[int(iid)] = enc_b64
        print(f"[OK] {len(db._local_store)} pre-encrypted templates loaded into DB.")
    else:
        print("[INFO] Re-encrypting templates using the provided CKKS context...")
        db.bulk_store(enrollment_templates, ckks_ctx, desc="Loading templates")

    return (enrollment_templates, verification_probes, identity_ids_sorted,
            ckks_ctx, db, projector, mds, cnn_model)


def _check_artifacts_exist():
    """Assert all required artifact files are present before attempting to load."""
    required = {
        "CNN weights"  : cfg.CNN_MODEL_PATH,
        "RP seeds"     : cfg.SEED_STORE_PATH,
        "MDS params"   : cfg.MDS_PARAMS_PATH,
        "CKKS context" : cfg.CKKS_CTX_PATH,
        "Checkpoint"   : cfg.CHECKPOINT_PATH,
    }
    missing = [name for name, path in required.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"Missing artifact files: {missing}\n"
            f"These files should be provided with the code submission.\n"
            f"If you downloaded only the source code, set\n"
            f"  cfg.USE_PRETRAINED_ARTIFACTS = False\n"
            f"in config.py to retrain from scratch."
        )
    for name, path in required.items():
        size = os.path.getsize(path)
        print(f"  [OK] {name:<16}: {path}  ({size/1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Training path — full pipeline from scratch
# ---------------------------------------------------------------------------

def _run_full_enrollment(enroll_samples, verify_samples):
    """
    Train the CNN and run the complete enrollment pipeline.
    Saves all artifacts to cfg.SAVE_DIR, overwriting any existing files.
    """
    print("[INFO] USE_PRETRAINED_ARTIFACTS = False — running full pipeline.")

    # CNN training
    cnn_model = train_cnn(cfg, enroll_samples, device)

    # CNN embeddings
    print("\n[3a] Extracting CNN embeddings...")
    enroll_embs_by_id, _, _ = extract_all_embeddings(
        cnn_model, enroll_samples, batch_size=128, desc="Enroll"
    )
    verify_embs_by_id, _, _ = extract_all_embeddings(
        cnn_model, verify_samples,  batch_size=128, desc="Verify"
    )

    # Cancelable transformation
    print("\n[3b] Applying cancelable transformation (random projection)...")
    projector = RandomProjector(cfg.RP_INPUT_DIM, cfg.RP_OUTPUT_DIM, cfg.SEED)
    projected_enroll = apply_rp_to_all(enroll_embs_by_id, projector, desc="RP Enroll")
    projected_verify = apply_rp_to_all(verify_embs_by_id,  projector, desc="RP Verify")
    projector.save(cfg.SEED_STORE_PATH)

    # MDS
    print("\n[3c] Fitting MDS...")
    identity_ids_sorted = sorted(projected_enroll.keys())
    X_fit = np.array(
        [projected_enroll[iid].mean(axis=0) for iid in identity_ids_sorted],
        dtype=np.float64,
    )
    mds = ClassicalMDS(n_components=cfg.MDS_DIMS)
    mds.fit_transform(X_fit)
    mds.save(cfg.MDS_PARAMS_PATH)

    print("\n[3d] Computing enrollment templates and verification probes...")
    enrollment_templates = compute_enrollment_templates(
        projected_enroll, mds, identity_ids_sorted
    )
    verification_probes = compute_verification_mds(
        projected_verify, mds, identity_ids_sorted
    )

    # CKKS encryption
    print("\n[3e] Creating CKKS context and encrypting templates...")
    ckks_ctx = get_or_create_ckks_context(cfg)
    verify_ckks_roundtrip(ckks_ctx, dims=cfg.MDS_DIMS)
    db = TemplateDatabase(cfg)
    db.bulk_store(enrollment_templates, ckks_ctx, desc="Encrypting")

    # Save checkpoint — include encrypted B64 strings so future loads
    # can use the saved context without re-encrypting
    encrypted_b64 = {iid: db._local_store[int(iid)] for iid in identity_ids_sorted}
    checkpoint = {
        "enrollment_templates" : enrollment_templates,
        "verification_probes"  : verification_probes,
        "identity_ids_sorted"  : identity_ids_sorted,
        "num_identities"       : len(identity_ids_sorted),
        "encrypted_b64"        : encrypted_b64,
        "config": {
            "embedding_dim"  : cfg.EMBEDDING_DIM,
            "rp_output_dim"  : cfg.RP_OUTPUT_DIM,
            "mds_dims"       : cfg.MDS_DIMS,
        },
    }
    with open(cfg.CHECKPOINT_PATH, "wb") as f:
        pickle.dump(checkpoint, f)
    print(f"[OK] Checkpoint saved: {cfg.CHECKPOINT_PATH}")

    return (enrollment_templates, verification_probes, identity_ids_sorted,
            ckks_ctx, db, projector, mds, cnn_model)
