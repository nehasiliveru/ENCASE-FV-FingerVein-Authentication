# =============================================================================
# ENCASE-FV
# feature_extraction/feature_encoding.py
#
# Classical Metric MDS for final dimensionality reduction (256-D -> 32-D).
# Nyström out-of-sample extension allows new probe vectors to be projected
# without refitting the entire model.
# =============================================================================

import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import cfg


class ClassicalMDS:
    """
    Classical metric MDS via double-centring + eigendecomposition (exact).
    Out-of-sample extension uses the Nyström formula.

    Usage
    -----
    mds = ClassicalMDS(n_components=32)
    X_train_mds = mds.fit_transform(X_train)   # (N, 32)
    x_new_mds   = mds.transform(x_new)         # (32,)
    mds.save("artifacts/mds_params.pkl")
    """

    def __init__(self, n_components: int = 32):
        self.n_components  = n_components
        self.scaler_       = StandardScaler()
        self.W_            = None   # eigenvectors  (N, k)
        self.Lambda_       = None   # eigenvalues   (k,)
        self.X_train_sc_   = None   # standardised training set
        self.X_train_mds_  = None   # MDS coordinates of training set
        self.is_fitted     = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit MDS on training set X (shape N × d) and return N × k coordinates.

        Explained variance ratio is printed to stderr for quick diagnostics.
        """
        N    = X.shape[0]
        X_sc = self.scaler_.fit_transform(X.astype(np.float64))
        self.X_train_sc_ = X_sc

        # Squared pairwise distance matrix
        sq_dists = np.sum((X_sc[:, None, :] - X_sc[None, :, :]) ** 2, axis=2)

        # Double-centring
        K = -0.5 * sq_dists
        H = np.eye(N) - (1.0 / N) * np.ones((N, N))
        B = H @ K @ H

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(B)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]

        # Retain only positive eigenvalues
        pos_mask = eigenvalues > 1e-10
        evals_pos, evecs_pos = eigenvalues[pos_mask], eigenvectors[:, pos_mask]

        k = min(self.n_components, evals_pos.shape[0])
        self.W_           = evecs_pos[:, :k]
        self.Lambda_      = evals_pos[:k]
        coords            = self.W_ * np.sqrt(self.Lambda_)
        self.X_train_mds_ = coords
        self.is_fitted    = True

        var_explained = evals_pos[:k].sum() / evals_pos.sum()
        print(f"  [MDS] Components: {k}  |  Variance explained: {var_explained:.4f}")
        return coords

    def transform(self, x_new: np.ndarray) -> np.ndarray:
        """Project a single new vector using the Nyström out-of-sample formula."""
        assert self.is_fitted, "Call fit_transform() before transform()."
        x_sc   = self.scaler_.transform(x_new.reshape(1, -1).astype(np.float64))[0]
        d2     = np.sum((self.X_train_sc_ - x_sc) ** 2, axis=1)
        k_new  = -0.5 * d2
        K_full = -0.5 * np.sum(
            (self.X_train_sc_[:, None, :] - self.X_train_sc_[None, :, :]) ** 2, axis=2
        )
        mean_col_K = np.mean(K_full, axis=1)
        b_new = k_new - np.mean(k_new) - mean_col_K + np.mean(K_full)
        return (self.W_.T @ b_new) / np.sqrt(self.Lambda_)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "W_":           self.W_,
                "Lambda_":      self.Lambda_,
                "scaler_":      self.scaler_,
                "X_train_sc_":  self.X_train_sc_,
                "X_train_mds_": self.X_train_mds_,
                "n_components": self.n_components,
            }, f)
        print(f"[OK] MDS params saved: {path}")

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.W_           = d["W_"]
        self.Lambda_      = d["Lambda_"]
        self.scaler_      = d["scaler_"]
        self.X_train_sc_  = d["X_train_sc_"]
        self.X_train_mds_ = d["X_train_mds_"]
        self.n_components = d["n_components"]
        self.is_fitted    = True
        print(f"[OK] MDS params loaded: {path}")


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def compute_enrollment_templates(projected_enroll_by_id: dict,
                                 mds: ClassicalMDS,
                                 identity_ids_sorted: list) -> dict:
    """
    For each identity, average all per-sample MDS coordinates to produce
    a single 32-D enrollment template.
    """
    templates = {}
    for iid in tqdm(identity_ids_sorted, desc="Enrollment MDS"):
        proj_vecs = projected_enroll_by_id[iid]
        mds_vecs  = np.array([mds.transform(proj_vecs[k])
                               for k in range(len(proj_vecs))])
        templates[iid] = mds_vecs.mean(axis=0)
    return templates


def compute_verification_mds(projected_verify_by_id: dict,
                              mds: ClassicalMDS,
                              identity_ids_sorted: list) -> dict:
    """
    Project each verification probe through MDS.
    Returns dict {identity_id -> list of 32-D probe arrays}.
    """
    probes = {}
    for iid in tqdm(identity_ids_sorted, desc="Verification MDS"):
        proj_vecs = projected_verify_by_id[iid]
        mds_vecs  = np.array([mds.transform(proj_vecs[k])
                               for k in range(len(proj_vecs))])
        probes[iid] = [mds_vecs[k] for k in range(len(mds_vecs))]
    return probes
