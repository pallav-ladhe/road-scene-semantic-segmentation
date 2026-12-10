
# Dataset Preparation and Preprocessing

[Back to README](../README.md)

## Dataset Overview

This project uses the comma10k dataset for multi-class road scene semantic segmentation.

| Parameter | Value |
|---|---|
| Dataset | comma10k |
| Provider | comma.ai |
| Original Images | 9,888 |
| Original Masks | 9,888 |
| Valid Image-Mask Pairs | 9,888 |
| Unique Driving Routes | 9,021 |
| Selected Subset | 1,000 |
| Original Resolution | 1164 x 874 |
| Model Input Resolution | 256 x 256 |
| License | MIT |

Source: [comma10k GitHub Repository](https://github.com/commaai/comma10k)

## Dataset Download

Git must be installed before downloading the dataset.

Execute the following commands from the project root.

```powershell
New-Item -ItemType Directory -Path datasets/comma10k -Force

git clone https://github.com/commaai/comma10k.git datasets/comma10k/raw

git -C datasets/comma10k/raw checkout 6c205fe4c43cc53b2b1befafb1060d0606555027
```

The recorded Git revision ensures that the same dataset version is used.

Verify the downloaded revision:

```powershell
git -C datasets/comma10k/raw rev-parse HEAD
```

Expected revision:

```text
6c205fe4c43cc53b2b1befafb1060d0606555027
```

Do not repeat the clone command if the dataset directory already exists.

## Raw Dataset Structure

```text
datasets/comma10k/
└── raw/
    ├── imgs/
    ├── masks/
    ├── LICENSE
    └── README.md
```

Verify the image and mask counts:

```powershell
(Get-ChildItem datasets/comma10k/raw/imgs -File).Count
(Get-ChildItem datasets/comma10k/raw/masks -File).Count
```

Both counts should be 9,888.

## Semantic Classes

| Class ID | Class Name | RGB Color |
|---:|---|---|
| 0 | Road | [64, 32, 32] |
| 1 | Lane markings | [255, 0, 0] |
| 2 | Undrivable | [128, 128, 96] |
| 3 | Movable objects | [0, 255, 102] |
| 4 | Ego vehicle | [204, 0, 255] |

## Dataset Inspection

```bash
python -m scripts.inspect_dataset
python -m scripts.visualize_dataset
```

Dataset inspection verifies image-mask correspondence, image dimensions and valid segmentation colors.

## Dataset Preparation

```bash
python -m scripts.prepare_dataset
```

The preparation pipeline:

- Selects a reproducible 1,000-image subset.
- Splits samples using driving route identifiers.
- Prevents route overlap between dataset splits.
- Resizes images using linear interpolation.
- Resizes segmentation masks using nearest-neighbor interpolation.
- Converts RGB masks into integer class-ID masks.

## Dataset Splits

| Split | Images | Percentage |
|---|---:|---:|
| Training | 700 | 70% |
| Validation | 150 | 15% |
| Testing | 150 | 15% |
| Total | 1,000 | 100% |

Random seed: 42.

## Prepared Dataset Structure

```text
datasets/comma10k/
├── raw/
├── processed/
└── metadata/
```

The preparation scripts generate processed samples, split information and validation metadata.

## Class Distribution and Weights

| Class | Original Pixel Distribution | Training Distribution | Class Weight |
|---|---:|---:|---:|
| Road | 19.2931% | 19.4706% | 0.4607 |
| Lane markings | 0.6112% | 0.6045% | 2.6144 |
| Undrivable | 51.8909% | 51.8791% | 0.2822 |
| Movable objects | 2.9400% | 2.6913% | 1.2391 |
| Ego vehicle | 25.2648% | 25.3546% | 0.4037 |

Calculate class weights using the training split:

```bash
python -m scripts.calculate_class_weights
```

The inverse square-root frequency method reduces the effect of class imbalance.

## Data Augmentation

Augmentation is applied during training only.

| Transformation | Probability |
|---|---:|
| Horizontal Flip | 0.5 |
| Brightness and Contrast | 0.3 |
| Hue and Saturation | 0.2 |
| Gaussian Blur | 0.1 |

Geometric transformations are applied consistently to images and masks.

## Normalization

Image pixel values are scaled to the range [0, 1] and normalized using ImageNet statistics.

| Parameter | RGB Values |
|---|---|
| Mean | [0.485, 0.456, 0.406] |
| Standard Deviation | [0.229, 0.224, 0.225] |

## DataLoader Verification

```bash
python -m scripts.verify_dataloader
python -m scripts.visualize_augmentations
```

| Parameter | Value |
|---|---:|
| Batch Size | 4 |
| Number of Workers | 0 |
| Pin Memory | False |

The pipeline is configured for CPU execution on Windows.

## Next Step

Follow the [model training instructions](training.md) after completing dataset preparation.

The complete dataset is not required for inference when a compatible trained checkpoint is already available.

## Dataset Attribution

The comma10k dataset is provided by comma.ai.

Copyright (c) 2020, Comma.ai, Inc.

Source: https://github.com/commaai/comma10k

The dataset and dataset-derived demonstration assets remain subject to the original MIT license.

The raw and processed datasets are excluded from this project's Git repository.

## Limitations

- Training uses a 1,000-image subset of the original dataset.
- Lane markings and movable objects occupy relatively few pixels.
- Resizing may reduce fine segmentation details.
- Generalization beyond the selected dataset has not been extensively evaluated.
