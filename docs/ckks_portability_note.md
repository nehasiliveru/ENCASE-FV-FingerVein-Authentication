# Technical Note: CKKS Context and Template Portability

## Why the CKKS context file is included in the submission

The CKKS context (`artifacts/ckks_context.pkl`) contains the encryption keys
used to produce the encrypted templates stored in `pipeline_checkpoint.pkl`.
For a reviewer to decrypt and verify the homomorphic matching results without
retraining, they must use the **same** context that was used for encryption.

This is why the context file is shared alongside the code — it is analogous to
sharing trained model weights so that a reviewer can run inference without
retraining.

## What the context file contains

| Component | Purpose |
|:----------|:--------|
| Public key | Encrypts plaintext vectors into ciphertexts |
| Secret key | Decrypts ciphertexts back to plaintext scalars |
| Galois keys | Enable vector rotations (used internally by TenSEAL) |
| Relinearisation keys | Enable ciphertext × ciphertext multiplication |
| Parameters | poly_mod_degree=8192, scale=2^40 (fixed, 128-bit security) |

## Security note for research purposes

Sharing the secret key is acceptable for **academic reproducibility** because:
1. The dataset (MMCBNU_6000) is publicly available — there is no private biometric data.
2. The purpose is to allow reviewers to verify the decrypted distances match the reported metrics.
3. In a real deployment, the secret key would never leave the authentication server.

## Suggested statement for the paper

> "The complete implementation, including pre-trained model weights, fitted
> transformation parameters, and the CKKS encryption context, is publicly
> available at [URL]. Reviewers can reproduce all reported metrics without
> retraining by setting `USE_PRETRAINED_ARTIFACTS = True` in `config.py`
> (the default) and running `python experiments/run_experiments.py`."
