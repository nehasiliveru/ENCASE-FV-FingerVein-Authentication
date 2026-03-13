# =============================================================================
# ENCASE-FV
# feature_extraction/vein_feature_extraction.py
#
# CNN architecture (FVeinCNN) trained with triplet loss, and batch-inference
# utilities for extracting 800-D L2-normalised embeddings from finger vein ROIs.
# =============================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import cfg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------

def build_training_transform():
    """Augmented transform used only during CNN training."""
    return transforms.Compose([
        transforms.Resize((cfg.IMG_HEIGHT, cfg.IMG_WIDTH)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def build_inference_transform():
    """Deterministic transform used for enrollment and verification (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((cfg.IMG_HEIGHT, cfg.IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


# ---------------------------------------------------------------------------
# CNN architecture
# ---------------------------------------------------------------------------

class FVeinCNN(nn.Module):
    """
    Finger Vein CNN Feature Extractor.

    Architecture:
        Conv(1 -> 32 -> 64 -> 128 -> 256) with BN + ReLU + MaxPool(2x2),
        followed by FC(flat -> 1024 -> embedding_dim).
    Output: embedding_dim-D L2-normalised embedding vector.

    Input image size : 1 × 60 × 120 (grayscale, height × width).
    Default output   : 800-D embedding.
    """

    def __init__(self, embedding_dim: int = 800):
        super(FVeinCNN, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(1,   32,  kernel_size=3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32,  64,  kernel_size=3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64,  128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2),
        )
        self._flat_dim    = self._get_flat_dim()
        self.fc_block     = nn.Sequential(
            nn.Linear(self._flat_dim, 1024), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(1024, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def _get_flat_dim(self) -> int:
        dummy = torch.zeros(1, 1, cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
        return int(np.prod(self.conv_block(dummy).shape[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.fc_block(x)
        return F.normalize(x, p=2, dim=1)   # L2-normalise output


# ---------------------------------------------------------------------------
# Triplet loss and training dataset
# ---------------------------------------------------------------------------

class TripletLoss(nn.Module):
    """
    Triplet loss using squared Euclidean distance.
    Loss = max(0, d(a,p) - d(a,n) + margin).
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        d_ap = torch.sum((anchor - positive) ** 2, dim=1)
        d_an = torch.sum((anchor - negative) ** 2, dim=1)
        loss = F.relu(d_ap - d_an + self.margin)
        frac_active = (loss > 0).float().mean().item()
        if frac_active < 0.05:
            print(f"  [WARN] Only {frac_active*100:.1f}% active triplets — "
                  "consider harder mining or longer training.")
        return loss.mean()


class TripletDataset(Dataset):
    """
    On-the-fly random triplet sampler.
    For each anchor sample, a positive (same identity) and a negative
    (different identity) are selected uniformly at random each epoch.
    """

    def __init__(self, samples, transform=None):
        import random
        self.transform = transform
        self.identity_to_paths = {}
        for path, label in samples:
            self.identity_to_paths.setdefault(label, []).append(path)
        self.identities = list(self.identity_to_paths.keys())
        self.neg_identity_map = {
            label: [i for i in self.identities if i != label]
            for label in self.identities
        }
        self.samples = samples
        self._random = random

    def __len__(self):
        return len(self.samples)

    def _load_img(self, path):
        img = Image.open(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img

    def __getitem__(self, idx):
        anchor_path, anchor_label = self.samples[idx]
        pos_path  = self._random.choice(self.identity_to_paths[anchor_label])
        neg_label = self._random.choice(self.neg_identity_map[anchor_label])
        neg_path  = self._random.choice(self.identity_to_paths[neg_label])
        return (
            self._load_img(anchor_path),
            self._load_img(pos_path),
            self._load_img(neg_path),
            anchor_label,
        )


# ---------------------------------------------------------------------------
# Training routine
# ---------------------------------------------------------------------------

def train_cnn(cfg, enroll_samples, device):
    """
    Train FVeinCNN with triplet loss or load pre-trained weights if a
    checkpoint already exists at cfg.CNN_MODEL_PATH.

    Parameters
    ----------
    cfg            : Config instance.
    enroll_samples : list of (path, identity_id) tuples.
    device         : torch.device.

    Returns
    -------
    cnn_model : FVeinCNN in eval mode with frozen weights.
    """
    import json, os
    from torch.utils.data import DataLoader

    cnn_model = FVeinCNN(embedding_dim=cfg.EMBEDDING_DIM).to(device)

    # ── Load pre-trained weights if available ──────────────────────────────
    if os.path.exists(cfg.CNN_MODEL_PATH):
        print(f"[INFO] Pre-trained weights found: {cfg.CNN_MODEL_PATH}")
        print("[INFO] Skipping training — loading existing model.")
        cnn_model.load_state_dict(torch.load(cfg.CNN_MODEL_PATH, map_location=device))
        cnn_model.eval()
        print("[OK] CNN model loaded.")
        return cnn_model

    print(f"[TRAIN] No checkpoint found. Training for {cfg.CNN_EPOCHS} epochs...")
    transform_train = build_training_transform()

    # 80 / 20 per-identity train / val split
    train_samples, val_samples = [], []
    id_groups = {}
    for path, label in enroll_samples:
        id_groups.setdefault(label, []).append(path)
    for label, paths in id_groups.items():
        split = max(1, int(len(paths) * 0.8))
        for p in paths[:split]:  train_samples.append((p, label))
        for p in paths[split:]:  val_samples.append((p, label))

    train_ds     = TripletDataset(train_samples, transform=transform_train)
    train_loader = DataLoader(train_ds, batch_size=cfg.CNN_BATCH_SIZE,
                              shuffle=True, num_workers=2, pin_memory=True)

    criterion = TripletLoss(margin=cfg.TRIPLET_MARGIN)
    optimizer = torch.optim.Adam(cnn_model.parameters(),
                                 lr=cfg.CNN_LR, weight_decay=cfg.CNN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                 step_size=cfg.STEP_LR_STEP,
                                                 gamma=cfg.STEP_LR_GAMMA)

    best_loss = float("inf")
    history   = []

    for epoch in range(1, cfg.CNN_EPOCHS + 1):
        cnn_model.train()
        epoch_loss = 0.0
        for anchors, positives, negatives, _ in tqdm(
            train_loader, desc=f"Epoch {epoch}/{cfg.CNN_EPOCHS}", leave=False
        ):
            anchors, positives, negatives = (
                anchors.to(device), positives.to(device), negatives.to(device)
            )
            optimizer.zero_grad()
            loss = criterion(cnn_model(anchors),
                             cnn_model(positives),
                             cnn_model(negatives))
            loss.backward()
            nn.utils.clip_grad_norm_(cnn_model.parameters(), max_norm=cfg.GRAD_CLIP)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        history.append(avg_loss)
        print(f"  Epoch {epoch:3d}/{cfg.CNN_EPOCHS} | "
              f"Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(cnn_model.state_dict(), cfg.CNN_MODEL_PATH)
            print(f"    → Best model saved (loss = {best_loss:.4f})")

    # Save loss history for reproducibility / plotting
    history_path = os.path.join(cfg.SAVE_DIR, "cnn_loss_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f)
    print(f"[OK] Training complete. Best loss: {best_loss:.4f}")
    print(f"[OK] Loss history saved: {history_path}")

    cnn_model.load_state_dict(torch.load(cfg.CNN_MODEL_PATH, map_location=device))
    cnn_model.eval()
    return cnn_model


# ---------------------------------------------------------------------------
# Batch inference dataset and extractor
# ---------------------------------------------------------------------------

class InferenceDataset(Dataset):
    """Simple dataset that loads (image, identity_id, path) tuples."""

    def __init__(self, samples, transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, identity_id = self.samples[idx]
        img = Image.open(path).convert("L")
        return self.transform(img), identity_id, path


@torch.no_grad()
def extract_all_embeddings(model, samples, batch_size=128, desc="Extracting"):
    """
    Extract CNN embeddings for all samples in one batched pass.

    Returns
    -------
    embeddings_by_id : dict  {identity_id -> list of embedding arrays}
    all_embeddings   : np.ndarray  shape (N, embedding_dim)
    all_labels       : np.ndarray  shape (N,)
    """
    transform = build_inference_transform()
    dataset   = InferenceDataset(samples, transform)
    loader    = DataLoader(dataset, batch_size=batch_size,
                           shuffle=False, num_workers=4, pin_memory=True)

    all_embeddings, all_labels = [], []
    model.eval()
    for batch_imgs, batch_ids, _ in tqdm(loader, desc=desc):
        embs = model(batch_imgs.to(device))
        all_embeddings.append(embs.cpu().numpy())
        all_labels.extend(batch_ids.numpy().tolist())

    all_embeddings   = np.vstack(all_embeddings)
    all_labels       = np.array(all_labels)
    embeddings_by_id = {}
    for emb, label in zip(all_embeddings, all_labels):
        embeddings_by_id.setdefault(int(label), []).append(emb)

    return embeddings_by_id, all_embeddings, all_labels
