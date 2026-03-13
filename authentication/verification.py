# =============================================================================
# ENCASE-FV
# authentication/verification.py
#
# Single-image and exhaustive verification routines:
#   - verify_one_image  : full pipeline demo for one query image.
#   - homomorphic_verify: CKKS-encrypted template lookup and distance.
#   - compute_exhaustive_scores: all genuine + impostor pairs for evaluation.
# =============================================================================

import time
import numpy as np

from config import cfg


# ---------------------------------------------------------------------------
# Homomorphic verification (encrypted domain)
# ---------------------------------------------------------------------------

def homomorphic_verify(mds_probe: np.ndarray,
                       identity_id: int,
                       ckks_ctx,
                       db,
                       threshold: float) -> dict:
    """
    Look up the encrypted enrollment template for ``identity_id``, compute
    the squared Euclidean distance in the encrypted domain, and return the
    authentication decision.

    Parameters
    ----------
    mds_probe   : 32-D probe vector (plaintext).
    identity_id : claimed identity.
    ckks_ctx    : TenSEAL CKKS context.
    db          : TemplateDatabase instance.
    threshold   : acceptance threshold (squared Euclidean distance).

    Returns
    -------
    dict with keys: accepted (bool), distance (float), threshold (float).
    """
    from encryption.homomorphic_encryption import (
        deserialize_ciphertext,
        compute_encrypted_squared_euclidean,
    )

    enc_b64 = db.fetch(identity_id)
    if enc_b64 is None:
        return {"accepted": False, "distance": float("inf"),
                "threshold": threshold, "error": "identity not enrolled"}

    enc_template = deserialize_ciphertext(enc_b64, ckks_ctx)
    distance     = compute_encrypted_squared_euclidean(enc_template, mds_probe)
    return {
        "accepted":  bool(distance <= threshold),
        "distance":  distance,
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Single-image pipeline demo
# ---------------------------------------------------------------------------

def verify_one_image(img_path: str,
                     claimed_id: int,
                     cnn_model,
                     projector,
                     mds,
                     ckks_ctx,
                     db,
                     threshold: float = 44.87,
                     device=None) -> dict:
    """
    Run the full ENCASE-FV pipeline on a single image and return the result.

    Pipeline:
        Image -> Preprocessing -> CNN -> Random Projection -> MDS -> CKKS -> Decision

    Parameters
    ----------
    img_path   : path to a .bmp finger vein ROI image.
    claimed_id : identity the query claims to be.
    threshold  : acceptance threshold (default = EER threshold from Section 6C).
    """
    import torch
    from PIL import Image
    from feature_extraction.vein_feature_extraction import build_inference_transform

    if device is None:
        device = next(cnn_model.parameters()).device

    step_times = []

    # ── Step 1: Image preprocessing ──────────────────────────────────────────
    t0  = time.perf_counter()
    img = Image.open(img_path).convert("L")
    x   = build_inference_transform()(img).unsqueeze(0).to(device)
    step_times.append(int((time.perf_counter() - t0) * 1000))

    # ── Step 2: CNN embedding ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    with torch.no_grad():
        emb = cnn_model(x).cpu().numpy()[0]
    step_times.append(int((time.perf_counter() - t0) * 1000))

    # ── Step 3: Random projection ─────────────────────────────────────────────
    t0        = time.perf_counter()
    projected = projector.project(emb, claimed_id)
    step_times.append(int((time.perf_counter() - t0) * 1000))

    # ── Step 4: MDS transform ─────────────────────────────────────────────────
    t0         = time.perf_counter()
    mds_coords = mds.transform(projected)
    step_times.append(int((time.perf_counter() - t0) * 1000))

    # ── Step 5: CKKS encryption ───────────────────────────────────────────────
    t0 = time.perf_counter()
    import tenseal as ts
    ts.ckks_vector(ckks_ctx, mds_coords.tolist())   # probe encryption (timing)
    step_times.append(int((time.perf_counter() - t0) * 1000))

    # ── Step 6: Homomorphic distance + decision ───────────────────────────────
    t0        = time.perf_counter()
    he_result = homomorphic_verify(mds_coords, claimed_id, ckks_ctx, db, threshold)
    step_times.append(int((time.perf_counter() - t0) * 1000))

    return {
        "identity_id" : claimed_id,
        "accepted"    : he_result["accepted"],
        "distance"    : round(he_result["distance"], 4),
        "threshold"   : threshold,
        "step_times"  : step_times,
        "total_ms"    : sum(step_times),
    }


# ---------------------------------------------------------------------------
# Exhaustive scoring (all genuine + impostor pairs)
# ---------------------------------------------------------------------------

def compute_exhaustive_scores(enrollment_templates: dict,
                               verification_probes: dict,
                               identity_ids_sorted: list,
                               template_matrix: np.ndarray,
                               id_to_idx: dict):
    """
    Compute all genuine and impostor squared Euclidean distances (vectorised).

    Each verification probe is compared against all 600 enrollment templates
    simultaneously using numpy broadcasting.

    Returns
    -------
    genuine_scores  : np.ndarray, shape (N_genuine,)
    impostor_scores : np.ndarray, shape (N_impostor,)
    """
    from tqdm import tqdm

    genuine_scores, impostor_scores = [], []
    for true_id in tqdm(identity_ids_sorted, desc="Exhaustive Scoring"):
        true_idx = id_to_idx[true_id]
        for probe_vec in verification_probes[true_id]:
            probe     = probe_vec.astype(np.float64)
            diffs     = template_matrix - probe[np.newaxis, :]
            all_dists = np.sum(diffs ** 2, axis=1)                # (N,) sq. Euclidean
            genuine_scores.append(float(all_dists[true_idx]))
            mask = np.ones(len(identity_ids_sorted), dtype=bool)
            mask[true_idx] = False
            impostor_scores.extend(all_dists[mask].tolist())

    return np.array(genuine_scores), np.array(impostor_scores)
