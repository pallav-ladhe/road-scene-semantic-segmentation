
# Model Architecture

[Back to README](../README.md)

## Overview

The model combines an ImageNet-pretrained MobileNetV2 encoder with a lightweight U-Net-style decoder.

The architecture was selected to balance segmentation accuracy, model size, and CPU inference performance.

## Architecture Summary

| Parameter | Value |
|---|---|
| Encoder | MobileNetV2 |
| Decoder | U-Net Style |
| Input Shape | 3 x 256 x 256 |
| Output Shape | 5 x 256 x 256 |
| Output Classes | 5 |
| Decoder Channels | 128, 64, 32, 16 |
| Skip Connections | 4 |
| Upsampling | Bilinear Interpolation |
| Total Parameters | 2,612,245 |
| Parameter Size | 10.09 MiB |

## Architecture Diagram

```mermaid
flowchart TD
    A["Input: 3 x 256 x 256"] --> E1["Encoder 1: 16 x 128 x 128"]
    E1 --> E2["Encoder 2: 24 x 64 x 64"]
    E2 --> E3["Encoder 3: 32 x 32 x 32"]
    E3 --> E4["Encoder 4: 96 x 16 x 16"]
    E4 --> E5["Encoder 5: 320 x 8 x 8"]
    E5 --> D4["Decoder: 128 x 16 x 16"]
    E4 -. Skip .-> D4
    D4 --> D3["Decoder: 64 x 32 x 32"]
    E3 -. Skip .-> D3
    D3 --> D2["Decoder: 32 x 64 x 64"]
    E2 -. Skip .-> D2
    D2 --> D1["Decoder: 16 x 128 x 128"]
    E1 -. Skip .-> D1
    D1 --> H["1 x 1 Convolution"]
    H --> O["Logits: 5 x 256 x 256"]
    O --> P["Class-ID Mask"]
```

## Encoder

The MobileNetV2 feature extractor provides five hierarchical feature stages.

| Stage | Channels | Spatial Resolution |
|---|---:|---|
| Stage 1 | 16 | 128 x 128 |
| Stage 2 | 24 | 64 x 64 |
| Stage 3 | 32 | 32 x 32 |
| Stage 4 | 96 | 16 x 16 |
| Stage 5 | 320 | 8 x 8 |

The original classification head is excluded.

## Decoder

Each decoder stage:

1. Upsamples the preceding feature map.
2. Concatenates the corresponding encoder feature map.
3. Applies convolution, batch normalization, and ReLU operations.

The final 1 x 1 convolution generates class logits, which are upsampled to the configured input resolution.

The predicted class-ID mask is obtained using argmax across the class dimension.

## Parameter Distribution

| Parameter Type | Baseline Training | Fine-Tuning |
|---|---:|---:|
| Total | 2,612,245 | 2,612,245 |
| Trainable | 800,533 | 2,069,717 |
| Frozen | 1,811,712 | 542,528 |

The baseline uses a frozen encoder.

Fine-tuning unfreezes the final encoder stage while retaining frozen encoder batch normalization behavior.

## End-to-End Pipeline

```mermaid
flowchart TD
    A[Dataset] --> B[Inspection and Validation]
    B --> C[Route-Based Splitting]
    C --> D[Preprocessing and Augmentation]
    D --> E[Baseline Training]
    E --> F[Encoder Fine-Tuning]
    F --> G[Independent Test Evaluation]
    G --> H[CPU Inference Optimization]
    H --> I[Image Inference]
    H --> J[Video Inference]
    I --> K[Streamlit Application]
    J --> K
    K --> L[Regression Testing]
```

## Model Verification

```bash
python -m scripts.verify_model
```

Verification covers:

- Parameter counts.
- Encoder feature dimensions.
- Synthetic forward pass.
- Real-batch inference.
- Output dimensions.
- Loss calculation.
- Backpropagation and gradients.

## Relevant Files

- `src/model.py`
- `src/losses.py`
- `configs/model.yaml`
- `scripts/verify_model.py`

## References

- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
