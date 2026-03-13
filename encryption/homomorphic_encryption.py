# =============================================================================
# ENCASE-FV
# encryption/homomorphic_encryption.py
#
# CKKS homomorphic encryption context management and ciphertext utilities.
# All cryptographic operations use TenSEAL (https://github.com/OpenMined/TenSEAL).
#
# Parameters used in the paper:
#   poly_modulus_degree = 8192
#   coeff_mod_bit_sizes = [60, 40, 40, 60]
#   global_scale        = 2^40
# =============================================================================

import base64
import pickle

import numpy as np
import tenseal as ts

from config import cfg


# ---------------------------------------------------------------------------
# CKKS context creation / persistence
# ---------------------------------------------------------------------------

def create_ckks_context(cfg) -> ts.Context:
    """
    Create a fresh CKKS context with the parameters specified in Config.
    Generates both Galois keys (for rotations) and relinearisation keys
    (required for ciphertext-ciphertext multiplication).
    """
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg.POLY_MOD_DEGREE,
        coeff_mod_bit_sizes=cfg.COEFF_MOD_BITS,
    )
    ctx.global_scale = cfg.GLOBAL_SCALE
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()
    return ctx


def save_ckks_context(ctx: ts.Context, path: str) -> None:
    """Serialise context (including secret key) to disk."""
    with open(path, "wb") as f:
        pickle.dump(ctx.serialize(save_secret_key=True), f)
    print(f"[OK] CKKS context saved: {path}")


def load_ckks_context(path: str) -> ts.Context:
    """Deserialise a previously saved CKKS context."""
    with open(path, "rb") as f:
        ctx = ts.context_from(pickle.load(f))
    print(f"[OK] CKKS context loaded: {path}")
    return ctx


def get_or_create_ckks_context(cfg) -> ts.Context:
    """Load CKKS context from disk or create and save it if not found."""
    import os
    if os.path.exists(cfg.CKKS_CTX_PATH):
        return load_ckks_context(cfg.CKKS_CTX_PATH)
    ctx = create_ckks_context(cfg)
    save_ckks_context(ctx, cfg.CKKS_CTX_PATH)
    return ctx


def verify_ckks_roundtrip(ctx: ts.Context, dims: int = 32, tol: float = 1e-3) -> None:
    """
    Sanity-check: encrypt a random vector, decrypt it, and assert that the
    maximum absolute error is below ``tol``.  Raises AssertionError on failure.
    """
    tv   = np.random.randn(dims).tolist()
    enc  = ts.ckks_vector(ctx, tv)
    err  = max(abs(a - b) for a, b in zip(tv, enc.decrypt()))
    assert err < tol, f"CKKS round-trip error too large: {err:.2e}"
    print(f"[OK] CKKS round-trip max error: {err:.2e}")


# ---------------------------------------------------------------------------
# Ciphertext utilities
# ---------------------------------------------------------------------------

def encrypt_vector(vec: np.ndarray, ctx: ts.Context) -> ts.CKKSVector:
    """Encrypt a numpy array as a CKKS vector."""
    return ts.ckks_vector(ctx, vec.astype(np.float64).tolist())


def serialize_ciphertext(enc_vec: ts.CKKSVector) -> str:
    """Serialise a CKKS ciphertext to a Base64 string (safe for database storage)."""
    return base64.b64encode(enc_vec.serialize()).decode("utf-8")


def deserialize_ciphertext(b64_str: str, ctx: ts.Context) -> ts.CKKSVector:
    """Deserialise a Base64-encoded CKKS ciphertext."""
    return ts.ckks_vector_from(ctx, base64.b64decode(b64_str.encode("utf-8")))


def compute_encrypted_squared_euclidean(enc_template: ts.CKKSVector,
                                        probe_vec: np.ndarray) -> float:
    """
    Compute the squared Euclidean distance between an encrypted enrollment
    template and a plaintext probe vector entirely in the encrypted domain.

    Procedure:
        diff    = enc_template - probe_vec          (ciphertext – plaintext)
        diff_sq = diff * diff                       (requires relin keys)
        result  = sum(decrypt(diff_sq))             (only the scalar is decrypted)

    Only the scalar distance value is ever decrypted; the template itself
    remains encrypted throughout.
    """
    diff    = enc_template - probe_vec.astype(np.float64).tolist()
    diff_sq = diff * diff
    return float(np.sum(diff_sq.decrypt()))
