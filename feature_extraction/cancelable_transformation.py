# =============================================================================
# ENCASE-FV
# feature_extraction/cancelable_transformation.py
#
# Per-identity cancelable biometric transformation via random projection.
# Each identity is mapped through a unique, deterministic, QR-orthonormal
# projection matrix derived from a SHA-256-seeded RNG.
#
# Cancellability: revoking a template requires only replacing the per-identity
# seed (stored separately), which yields a completely different projection
# matrix and therefore a non-invertible, unlinkable new template.
# =============================================================================

import hashlib
import pickle

import numpy as np

from config import cfg


class RandomProjector:
    """
    Per-identity deterministic random projection (800-D -> 256-D).

    For identity ``i``, the projection matrix M_i is derived as:
        seed_i  = SHA-256(global_seed || i) mod 2^31
        R_i     = Normal(0, 1, shape=(input_dim, output_dim))  [seeded with seed_i]
        M_i, _  = QR(R_i)          # QR ensures orthonormality
        M_i     = M_i[:, :output_dim]

    This design guarantees:
      - Determinism    : same seed always produces the same matrix.
      - Orthonormality : preserves relative distances (isometry up to scaling).
      - Unlinkability  : different global_seed => completely different matrices.
    """

    def __init__(self,
                 input_dim:   int = 800,
                 output_dim:  int = 256,
                 global_seed: int = 42):
        self.input_dim   = input_dim
        self.output_dim  = output_dim
        self.global_seed = global_seed
        self._seed_store: dict = {}

    # ── seed derivation ─────────────────────────────────────────────────────

    def _get_seed(self, identity_id: int) -> int:
        """Derive a per-identity integer seed deterministically."""
        if identity_id not in self._seed_store:
            h = hashlib.sha256(
                f"{self.global_seed}_{identity_id}".encode()
            ).hexdigest()
            self._seed_store[identity_id] = int(h, 16) % (2 ** 31)
        return self._seed_store[identity_id]

    def _get_matrix(self, identity_id: int) -> np.ndarray:
        """Build (or retrieve from cache) the orthonormal projection matrix for identity_id."""
        rng = np.random.RandomState(self._get_seed(identity_id))
        R   = rng.randn(self.input_dim, self.output_dim).astype(np.float64)
        Q, _ = np.linalg.qr(R)
        return Q[:, : self.output_dim]

    # ── projection interface ─────────────────────────────────────────────────

    def project(self, embedding: np.ndarray, identity_id: int) -> np.ndarray:
        """Project a single embedding vector."""
        return embedding @ self._get_matrix(identity_id)

    def project_batch(self, embeddings: np.ndarray, identity_id: int) -> np.ndarray:
        """Project a batch of embeddings (all assumed to belong to identity_id)."""
        return embeddings @ self._get_matrix(identity_id)

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Persist the seed store so the same matrices are available across sessions."""
        with open(path, "wb") as f:
            pickle.dump({
                "seed_store":  self._seed_store,
                "global_seed": self.global_seed,
                "input_dim":   self.input_dim,
                "output_dim":  self.output_dim,
            }, f)
        print(f"[OK] RandomProjector saved: {path}")

    def load(self, path: str) -> None:
        """Load a previously saved seed store."""
        with open(path, "rb") as f:
            d = pickle.load(f)
        self._seed_store = d["seed_store"]
        self.global_seed = d["global_seed"]
        self.input_dim   = d["input_dim"]
        self.output_dim  = d["output_dim"]
        print(f"[OK] RandomProjector loaded: {path}")


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def apply_rp_to_all(embeddings_by_id: dict, projector: RandomProjector,
                    desc: str = "RP") -> dict:
    """
    Apply random projection to all identity embeddings.

    Parameters
    ----------
    embeddings_by_id : dict  {identity_id -> list of embedding arrays}
    projector        : RandomProjector instance.
    desc             : label for tqdm progress bar.

    Returns
    -------
    projected : dict  {identity_id -> np.ndarray of shape (n_images, output_dim)}
    """
    from tqdm import tqdm
    projected = {}
    for identity_id, emb_list in tqdm(embeddings_by_id.items(), desc=desc):
        embs = np.array(emb_list, dtype=np.float64)
        projected[identity_id] = projector.project_batch(embs, identity_id)
    return projected
