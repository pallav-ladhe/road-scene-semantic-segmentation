
# Third-Party Notices

This project uses third-party datasets, pretrained model
components, software libraries, and demonstration assets.

These materials remain subject to their respective licenses
and applicable terms.

## 1. comma10k Dataset

- Provider: comma.ai
- Copyright (c) 2020, Comma.ai, Inc.
- License: MIT
- Source: https://github.com/commaai/comma10k
- Dataset revision: `6c205fe4c43cc53b2b1befafb1060d0606555027`

The original dataset is used for training, validation,
testing, and segmentation demonstrations.

Dataset-derived demonstration assets include:

- `docs/assets/samples/segmentation_example.png`
- `docs/assets/samples/best_prediction.png`
- `docs/assets/samples/challenging_prediction.png`
- `docs/assets/screenshots/image_segmentation1.png`
- `docs/assets/screenshots/image_segmentation2.png`

The original copyright and permission notice is retained
in [comma10k License](docs/licenses/comma10k_LICENSE.txt).

The raw and processed datasets are not distributed with
this repository.

## 2. Demonstration Video

- Title: Cars Traveling on Expressway
- Creator: 8 K
- Provider: Pexels
- Source: https://www.pexels.com/video/cars-traveling-on-expressway-5382495/
- License: https://www.pexels.com/license/

The footage was used for video segmentation testing,
performance benchmarking, and demonstration.

A modified side-by-side segmentation frame is included at:

`docs/assets/samples/video_segmentation_example.png`

The original video is not distributed with this repository.

Pexels-derived material remains subject to the Pexels
License and is not relicensed under the project's
source code license.

## 3. Pretrained MobileNetV2 Encoder

- Library: Torchvision
- Architecture: MobileNetV2
- Pretrained weights: `MobileNet_V2_Weights.DEFAULT`
- Training dataset: ImageNet-1K
- Source: https://github.com/pytorch/vision
- Documentation: https://docs.pytorch.org/vision/stable/models.html

The segmentation model uses a pretrained MobileNetV2
encoder followed by a custom U-Net-style decoder.

Torchvision is installed as an external dependency.

Pretrained model weights may be subject to separate
licensing and dataset-derived conditions.

The original pretrained weights and the project's
fine-tuned checkpoint are not distributed with this
repository.

## 4. Research References

### MobileNetV2

MobileNetV2: Inverted Residuals and Linear Bottlenecks

Sandler et al., 2018.

https://arxiv.org/abs/1801.04381

### U-Net

U-Net: Convolutional Networks for Biomedical Image
Segmentation

Ronneberger, Fischer, and Brox, 2015.

https://arxiv.org/abs/1505.04597

## 5. Software Dependencies

The project uses the following external Python libraries:

| Dependency | Official Project |
|---|---|
| PyTorch | https://pytorch.org/ |
| Torchvision | https://github.com/pytorch/vision |
| NumPy | https://numpy.org/ |
| OpenCV | https://opencv.org/ |
| Pillow | https://python-pillow.org/ |
| Albumentations | https://albumentations.ai/ |
| Matplotlib | https://matplotlib.org/ |
| Pandas | https://pandas.pydata.org/ |
| Streamlit | https://streamlit.io/ |
| tqdm | https://github.com/tqdm/tqdm |
| PyYAML | https://pyyaml.org/ |

Dependencies are installed separately using
`requirements.txt`.

Each dependency remains subject to its own license
and applicable third-party notices.

## 6. License Scope

The project's source code license applies to the original
project implementation.

It does not replace or override the licenses of external
datasets, pretrained weights, third-party media, software
dependencies, or other externally sourced material.
