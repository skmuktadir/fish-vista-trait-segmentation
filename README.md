# Fish-Vista Trait Segmentation

Multi-class fish anatomical trait segmentation on the [Fish-Vista](https://www.kaggle.com/datasets/humairazannat/fish-vista) dataset, with a strong U-Net baseline and a proposed attention- and boundary-aware architecture (**BAMS-Net**). Includes full explainability (XAI) analysis.

Both notebooks are self-contained and run end-to-end on a single **Kaggle T4 GPU**.

## Task

10-class semantic segmentation of fish anatomy:

`Background · Head · Eye · Dorsal fin · Pectoral fin · Pelvic fin · Anal fin · Caudal fin · Adipose fin · Barbel`

Dataset: 6,132 museum-specimen images (train/val/test = 4,109 / 289 / 1,416 after cleaning), 310 families, 3,338 species. The challenge is extreme class imbalance and thin/small structures — barbels and adipose fins occupy a fraction of a percent of pixels.

## Notebooks

| Notebook | Description |
|---|---|
| [`notebooks/01_baseline_unet_resnet34.ipynb`](notebooks/01_baseline_unet_resnet34.ipynb) | U-Net + ResNet34 baseline. Preprocessing, ENet class weighting, Dice+CE loss, full metrics and figures. |
| [`notebooks/02_bamsnet.ipynb`](notebooks/02_bamsnet.ipynb) | **BAMS-Net** — SE-ResNeXt50 encoder + attention-gated skips + ASPP + boundary-aware auxiliary head. Adds intrinsic attention-map and Seg-Grad-CAM XAI. |

## BAMS-Net Architecture

Motivated by the baseline's failure modes (barbel, thin fins), BAMS-Net targets thin-structure and small-object segmentation:

1. **SE-ResNeXt50 encoder** (ImageNet-pretrained) — strong multi-scale features.
2. **Attention-gated skip connections** — suppress background, focus on small traits; the gate coefficients double as the intrinsic XAI maps.
3. **ASPP bottleneck** — atrous multi-scale context for elongated structures (barbels).
4. **Boundary-aware auxiliary head** — a parallel edge-prediction branch; thin structures are almost all boundary, so this sharpens the weakest classes.

Loss = Dice + weighted-CE (segmentation) + boundary BCE (auxiliary).

## Results (test split)

| Class | Baseline IoU | BAMS-Net IoU | Δ |
|---|---|---|---|
| Background | 0.986 | 0.987 | +0.001 |
| Head | 0.871 | 0.879 | +0.008 |
| Eye | 0.859 | 0.868 | +0.009 |
| Dorsal fin | 0.891 | 0.906 | +0.015 |
| Pectoral fin | 0.724 | 0.746 | +0.022 |
| Pelvic fin | 0.838 | 0.850 | +0.012 |
| Anal fin | 0.871 | 0.882 | +0.011 |
| Caudal fin | 0.913 | 0.927 | +0.014 |
| Adipose fin | 0.744 | 0.734 | −0.010 |
| Barbel | 0.295 | 0.330 | +0.035 |
| **mIoU (no bg)** | **0.778** | **0.791** | **+0.013** |

BAMS-Net also reports overall test pixel accuracy 0.988 and frequency-weighted IoU 0.977. The largest gains are on the thin-structure classes the architecture targets (barbel, pectoral fin).

## Explainability (XAI)

- **Intrinsic attention maps** — attention-gate coefficients at every decoder level, showing where the model focuses per trait (no post-hoc approximation).
- **Seg-Grad-CAM** — class-specific saliency (defaults to the weak classes: barbel, pectoral fin, adipose fin) confirming the model localizes real anatomical evidence.

## Usage

The notebooks are written for Kaggle with the Fish-Vista dataset attached at
`/kaggle/input/datasets/humairazannat/fish-vista`. To run:

1. Create a Kaggle notebook, attach the dataset, and enable the **T4 GPU** accelerator.
2. Upload the notebook and run all cells (the first cell installs dependencies).

To run elsewhere, adjust the `ROOT` path in the config cell and install:

```bash
pip install -r requirements.txt
```

## Repository layout

```
fish-vista-trait-segmentation/
├── notebooks/
│   ├── 01_baseline_unet_resnet34.ipynb
│   └── 02_bamsnet.ipynb
├── assets/              # figures (populated after a run)
├── requirements.txt
├── LICENSE
└── README.md
```

## Notes on the data

Fish-Vista images carry a mix of licenses (many are "Usage Conditions Apply", others CC BY / CC0 variants). The dataset itself is not redistributed here — only code. Filter by the `license` column before publishing any derived crops or masks.

## License

Code released under the MIT License (see [`LICENSE`](LICENSE)). The Fish-Vista dataset retains its original per-image licensing.
