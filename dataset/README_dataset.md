# Dataset Information — MMCBNU_6000

## Dataset Name
**MMCBNU_6000** (Multimedia and Mobile Communication Laboratory, Chonbuk National University)

## Source / Download
- **Hugging Face:** https://huggingface.co/datasets/luyu0311/MMCBNU_6000
- **Original lab page:** http://multilab.jbnu.ac.kr/MMCBNU_6000

## License
Academic / non-commercial research use only. Please cite the original dataset
paper if you use this dataset in your work.

## Dataset Statistics

| Property               | Value                          |
|:-----------------------|:-------------------------------|
| Total subjects         | 100                            |
| Fingers per subject    | 6 (L_Fore, L_Middle, L_Ring, R_Fore, R_Middle, R_Ring) |
| Images per finger      | 10                             |
| Total images           | 6,000                          |
| Image format           | BMP (grayscale, pre-cropped ROI) |
| Image resolution       | 60 × 120 pixels (H × W)        |

## Train / Test Split Used in the Paper

| Split          | Images per identity | Total images | Total identities |
|:---------------|:--------------------|:-------------|:-----------------|
| Enrollment     | 8                   | 4,800        | 600              |
| Verification   | 2                   | 1,200        | 600              |
| **Total**      | **10**              | **6,000**    | **600**          |

- One identity = one (subject, finger) pair → 100 subjects × 6 fingers = **600 identities**.
- Enrollment images: first 8 images (indices 0–7) per identity.
- Verification images: next 2 images (indices 8–9) per identity.
- **No overlap** between enrollment and verification sets (asserted in code).
- Genuine pairs: 600 × 2 = **1,200**
- Impostor pairs: 1,200 × 599 = **718,800**

## Folder Structure After Extraction

```
data/
└── ROIs/
    ├── 001/
    │   ├── L_Fore/
    │   │   ├── 001_L_Fore_01.bmp
    │   │   ├── 001_L_Fore_02.bmp
    │   │   └── ... (10 images)
    │   ├── L_Middle/
    │   ├── L_Ring/
    │   ├── R_Fore/
    │   ├── R_Middle/
    │   └── R_Ring/
    ├── 002/
    │   └── ...
    └── 100/
        └── ...
```

## Download Instructions

### Option A — Hugging Face `datasets` library (recommended)

```bash
pip install datasets
python dataset/download_dataset.py
```

### Option B — Manual download

1. Visit https://huggingface.co/datasets/luyu0311/MMCBNU_6000
2. Download and extract the archive.
3. Move the `ROIs/` folder to `data/ROIs/`.
4. Confirm structure: `data/ROIs/` should contain 100 numbered person folders.

## Preprocessing Applied

All images are already pre-cropped ROIs supplied by the dataset authors.
The only preprocessing applied in the ENCASE-FV pipeline is:

| Step               | Details                                               |
|:-------------------|:------------------------------------------------------|
| Colour conversion  | RGB → grayscale (single channel)                      |
| Resize             | Bilinear resize to 60 × 120 pixels (H × W)           |
| Normalisation      | Pixel values normalised: mean = 0.5, std = 0.5        |
| Augmentation       | Training only: HFlip (p=0.5), Rotation (±10°), ColorJitter (±0.15), RandomAffine |

No augmentation is applied during verification / evaluation.

## Citation

If you use the MMCBNU_6000 dataset, please cite:

```
Lu, Y. et al. "MMCBNU_6000: A Finger Vein Database."
Available at: https://huggingface.co/datasets/luyu0311/MMCBNU_6000
```
