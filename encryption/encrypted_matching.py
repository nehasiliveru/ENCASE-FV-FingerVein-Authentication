# =============================================================================
# ENCASE-FV
# encryption/encrypted_matching.py
#
# Template database interface (MongoDB with automatic local fallback) and
# homomorphic matching / verification logic.
# =============================================================================

import os
import numpy as np

from encryption.homomorphic_encryption import (
    encrypt_vector,
    serialize_ciphertext,
    deserialize_ciphertext,
    compute_encrypted_squared_euclidean,
)
from config import cfg


# ---------------------------------------------------------------------------
# Template database
# ---------------------------------------------------------------------------

class TemplateDatabase:
    """
    Stores and retrieves Base64-encoded CKKS ciphertexts.

    MongoDB is used when MONGO_URL is set; otherwise an in-memory dict is used
    as a local fallback so the pipeline runs without any external dependencies.
    """

    def __init__(self, cfg):
        self._local_store: dict = {}
        self._use_mongo = False
        self._collection = None

        if cfg.MONGO_URL:
            try:
                from pymongo import MongoClient
                client = MongoClient(cfg.MONGO_URL, serverSelectionTimeoutMS=5000)
                client.server_info()   # raises on connection failure
                db = client[cfg.MONGO_DB]
                self._collection = db[cfg.MONGO_COLLECTION]
                self._use_mongo  = True
                print(f"[DB] MongoDB connected: '{cfg.MONGO_DB}.{cfg.MONGO_COLLECTION}'")
            except Exception as exc:
                print(f"[DB] MongoDB unavailable ({type(exc).__name__}) — "
                      "using local in-memory store.")
        else:
            print("[DB] MONGO_URL not set — using local in-memory store.")

    # ── write ────────────────────────────────────────────────────────────────

    def store(self, identity_id: int, enc_b64: str) -> None:
        """Upsert an encrypted template for identity_id."""
        self._local_store[int(identity_id)] = enc_b64
        if self._use_mongo:
            try:
                self._collection.update_one(
                    {"identity_id": int(identity_id)},
                    {"$set": {"identity_id": int(identity_id),
                              "encrypted_template": enc_b64}},
                    upsert=True,
                )
            except Exception as exc:
                print(f"[DB] Store failed (id={identity_id}): {exc}")

    def bulk_store(self, templates: dict, ckks_ctx, desc: str = "Encrypting") -> None:
        """
        Encrypt and store all enrollment templates.
        Only identities not already in the database are uploaded.

        Parameters
        ----------
        templates : dict {identity_id -> np.ndarray of shape (MDS_DIMS,)}
        ckks_ctx  : TenSEAL CKKS context.
        """
        from tqdm import tqdm
        from pymongo import UpdateOne

        # Determine which identities are missing
        if self._use_mongo:
            existing = set(
                doc["identity_id"]
                for doc in self._collection.find({}, {"identity_id": 1, "_id": 0})
            )
        else:
            existing = set(self._local_store.keys())

        missing = [iid for iid in templates if int(iid) not in existing]

        if not missing:
            print("[DB] All templates already stored — nothing to upload.")
            # Populate local cache from MongoDB
            if self._use_mongo and not self._local_store:
                for doc in self._collection.find(
                    {}, {"identity_id": 1, "encrypted_template": 1, "_id": 0}
                ):
                    self._local_store[int(doc["identity_id"])] = doc["encrypted_template"]
            return

        print(f"[DB] Encrypting and uploading {len(missing)} templates...")
        batch, batch_size = [], 10

        for iid in tqdm(missing, desc=desc):
            enc_vec = encrypt_vector(templates[iid], ckks_ctx)
            enc_b64 = serialize_ciphertext(enc_vec)
            self._local_store[int(iid)] = enc_b64

            if self._use_mongo:
                batch.append(UpdateOne(
                    {"identity_id": int(iid)},
                    {"$set": {"identity_id": int(iid), "encrypted_template": enc_b64}},
                    upsert=True,
                ))
                if len(batch) >= batch_size:
                    self._collection.bulk_write(batch)
                    batch = []

        if self._use_mongo and batch:
            self._collection.bulk_write(batch)

        print(f"[DB] {len(missing)} templates stored. "
              f"Total in local cache: {len(self._local_store)}")

    # ── read ─────────────────────────────────────────────────────────────────

    def fetch(self, identity_id: int):
        """Return the Base64-encoded ciphertext for identity_id, or None."""
        if int(identity_id) in self._local_store:
            return self._local_store[int(identity_id)]
        if self._use_mongo:
            try:
                doc = self._collection.find_one(
                    {"identity_id": int(identity_id)},
                    {"encrypted_template": 1, "_id": 0},
                )
                if doc:
                    enc_b64 = doc["encrypted_template"]
                    self._local_store[int(identity_id)] = enc_b64
                    return enc_b64
            except Exception as exc:
                print(f"[DB] Fetch failed (id={identity_id}): {exc}")
        return None

    def __len__(self):
        return len(self._local_store)
