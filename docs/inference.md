
# Image and Video Inference

[Back to README](../README.md)

## Model Setup

Inference requires a compatible trained MobileNetV2 U-Net checkpoint.

The full comma10k training dataset is not required.

### Checkpoint Information

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 U-Net |
| Training Run | finetuned_v2 |
| Checkpoint Filename | best.pth |
| Checkpoint Epoch | 9 |
| Checkpoint Size | 26.02 MiB |
| Best Validation Mean IoU | 81.73% |
| Test Mean IoU | 80.60% |
| Test Pixel Accuracy | 96.01% |

### Checkpoint Availability

Trained model weights are not included in the Git repository.

Public checkpoint distribution is subject to the applicable pretrained weight redistribution terms.

Until a checkpoint is publicly available, follow the [dataset preparation](dataset.md) and [training instructions](training.md) to generate a compatible checkpoint locally.

### Checkpoint Installation

The inference configuration expects the checkpoint at:

```text
models/finetuned_v2/best.pth
```

Create the destination directory if necessary:

```powershell
New-Item -ItemType Directory -Path models/finetuned_v2 -Force
```

Place the compatible checkpoint in this directory.

### Original Checkpoint Verification

The SHA256 checksum of the original project checkpoint is:

```text
8CBB5E2030A2EFC2258F7F86B2C18968A28D30A9F80FF164A3A71AFE1847DF59
```

Verify the original checkpoint using PowerShell:

```powershell
Get-FileHash models/finetuned_v2/best.pth -Algorithm SHA256
```

Independently trained checkpoints may have different checksums and performance metrics.

### Model Provenance

The encoder was initialized using Torchvision MobileNetV2 ImageNet-pretrained weights through `MobileNet_V2_Weights.DEFAULT`.

Baseline training uses a frozen encoder, followed by partial encoder fine-tuning.

The inference implementation initializes the architecture without downloading pretrained weights and loads the locally available checkpoint using `weights_only=True`.

## Inference Configuration

Configuration file: `configs/inference.yaml`

| Parameter | Value |
|---|---|
| Device | CPU |
| CPU Threads | 4 |
| Model Input Resolution | 256 x 256 |
| Overlay Alpha | 0.4 |
| Output Directory | outputs/inference |

## Inference Pipeline

1. Load and validate the input image.
2. Resize the image to the configured model resolution.
3. Normalize the image and create an input tensor.
4. Execute the trained segmentation model.
5. Convert predicted logits into class IDs.
6. Restore the original image dimensions.
7. Generate the color mask, overlay and optional class statistics.

## Single-Image Segmentation

```bash
python -m scripts.predict_image --image path/to/image.jpg
```

Specify a custom output directory:

```bash
python -m scripts.predict_image --image path/to/image.jpg --output outputs/inference/custom
```

### Generated Outputs

```text
original.png
mask.png
color_mask.png
overlay.png
prediction_report.json
```

The JSON report contains image dimensions, predicted class distribution and processing latency.

Supported image formats: PNG, JPG, JPEG, BMP and WEBP.

## Batch-Image Segmentation

```bash
python -m scripts.predict_batch --input path/to/images
```

Limit the number of processed images:

```bash
python -m scripts.predict_batch --input path/to/images --limit 10
```

## Video Segmentation

```bash
python -m scripts.predict_video --video path/to/video.mp4 --mode overlay
```

### Supported Visualization Modes

| Mode | Description |
|---|---|
| overlay | Original video blended with predicted segmentation |
| mask | Color-coded semantic segmentation |
| side_by_side | Original video and segmentation overlay side by side |

Process a limited number of frames:

```bash
python -m scripts.predict_video --video path/to/video.mp4 --mode side_by_side --max-frames 120
```

### Video Outputs

The video pipeline generates a processed MP4 video and a JSON performance report.

Output videos preserve the input playback frame rate and use the configured MP4 codec.

Original audio is not preserved.

## Streamlit Application

```bash
python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

See [Application Documentation](application.md) for screenshots, features and usage instructions.

## Dataset-Independent Verification

The predictor was successfully initialized and tested while the comma10k dataset directory was temporarily unavailable.

The verification used a synthetic RGB image of size 640 x 480.

All predicted mask and overlay dimensions matched the input dimensions.

This verifies that the predictor does not directly depend on the original training dataset.

## Verification Scripts

```bash
python -m scripts.verify_inference
python -m scripts.verify_video_inference
```

These project verification scripts may require prepared test dataset samples.

For verification prerequisites, see [Testing](testing.md).

## Performance

See [Experiments](experiments.md) for CPU inference performance, optimization techniques and benchmark results.

## Limitations

- A compatible trained checkpoint is required.
- Video processing speed depends on hardware and input resolution.
- Video processing is below real-time 24 FPS on the tested CPU.
- Browser playback depends on MP4 codec support.
- The model is not validated for safety-critical use.
