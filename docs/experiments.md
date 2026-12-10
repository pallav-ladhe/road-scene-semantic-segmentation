
# Experiments and Performance Optimization

[Back to README](../README.md)

## Experiment Objectives

- Evaluate partial encoder fine-tuning.
- Identify suitable CPU thread settings.
- Reduce unnecessary inference computations.
- Improve image and video processing throughput.
- Preserve segmentation outputs.

## Experiment 1 - Baseline vs Fine-Tuning

| Parameter | Baseline | Fine-Tuned |
|---|---:|---:|
| Training Epochs | 10 | 10 |
| Trainable Parameters | 800,533 | 2,069,717 |
| Best Validation Mean IoU | 80.31% | 81.73% |
| Best Epoch | 10 | 9 |

![Training Performance Comparison](assets/results/training_comparison.png)

Partial encoder fine-tuning improved validation Mean IoU by 1.42 percentage points.

Fine-tuning starts from the trained baseline checkpoint rather than from an independent initialization.

## Experiment 2 - CPU Thread Configuration

| CPU Threads | Baseline Image Latency | Baseline Throughput |
|---:|---:|---:|
| 1 | 86.48 ms | 11.56 img/s |
| 2 | 72.42 ms | 13.81 img/s |
| 4 | 68.12 ms | 14.68 img/s |

Four CPU threads achieved the best observed performance among the tested configurations.

Prediction signatures remained identical across the three configurations for the sampled images.

## Experiment 3 - Image Inference Optimization

### Optimization Techniques

- Colorize low-resolution masks before upscaling.
- Make overlay and class statistics generation optional.
- Reduce redundant postprocessing operations.
- Retain the original model and checkpoint.

### Results

| CPU Threads | Baseline Latency | Optimized Latency | Reduction |
|---:|---:|---:|---:|
| 1 | 86.48 ms | 71.43 ms | 17.41% |
| 2 | 72.42 ms | 63.29 ms | 12.61% |
| 4 | 68.12 ms | 52.58 ms | 22.81% |

![Image Inference Optimization](assets/results/image_optimization.png)

### Detailed Four-Thread Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Preprocessing | 1.61 ms | 1.64 ms |
| Model Inference | 37.40 ms | 40.25 ms |
| Postprocessing | 27.41 ms | 8.90 ms |
| Mean Wall-Clock Latency | 68.12 ms | 52.58 ms |
| P95 Wall-Clock Latency | 75.22 ms | 58.30 ms |
| Throughput | 14.68 img/s | 19.02 img/s |

Postprocessing latency was reduced by 67.54%, while overall throughput improved by 29.56%.

The optimized inference timing includes argmax operations previously counted within postprocessing. Internal stage timings are therefore not strictly equivalent.

Wall-clock latency is the primary comparison metric.

## Experiment 4 - Video Inference Optimization

### Optimization Techniques

- Generate only the required video visualization.
- Skip per-frame class distribution calculations.
- Avoid unnecessary overlay generation.
- Reduce redundant color-space conversions.
- Generate color masks before restoring full resolution.

### Processing Throughput

| Mode | Baseline FPS | Optimized FPS | Improvement |
|---|---:|---:|---:|
| Overlay | 11.94 | 16.98 | 42.24% |
| Mask | 12.31 | 18.64 | 51.35% |
| Side-by-Side | 10.49 | 14.44 | 37.72% |

![Video Inference Optimization](assets/results/video_optimization.png)

### Frame Latency

| Mode | Baseline | Optimized | Reduction |
|---|---:|---:|---:|
| Overlay | 83.75 ms | 58.88 ms | 29.70% |
| Mask | 81.21 ms | 53.66 ms | 33.93% |
| Side-by-Side | 95.35 ms | 69.24 ms | 27.39% |

### Postprocessing Latency

| Mode | Baseline | Optimized | Reduction |
|---|---:|---:|---:|
| Overlay | 27.60 ms | 2.88 ms | 89.58% |
| Mask | 27.35 ms | 1.64 ms | 93.99% |
| Side-by-Side | 27.78 ms | 5.45 ms | 80.40% |

Internal video timing boundaries changed during optimization. End-to-end processing FPS and frame latency are the primary performance comparison metrics.

## Benchmark Methodology

| Parameter | Configuration |
|---|---|
| Processor | Intel Core i5-1135G7 |
| RAM | 8 GB |
| Device | CPU |
| Checkpoint Epoch | 9 |
| Image Samples | 5 |
| Image Warmup Iterations | 5 per thread setting |
| Timed Image Iterations | 30 per thread setting |
| CPU Thread Settings | 1, 2, 4 |
| Video Resolution | 1280 x 720 |
| Video Playback FPS | 24 |
| Video Frames | 120 per mode |
| Video CPU Threads | 4 |

The baseline and optimized implementations were benchmarked using identical input selections and benchmark configurations.

## Prediction Equivalence

| Verification | Result |
|---|---|
| Sampled Test Images | 5/5 passed |
| Image Output Signatures | Identical |
| Class Distribution | Identical |
| Sampled Video Frames | 10/10 passed |
| Video Visualization Comparisons | 30/30 passed |
| Output Video Metadata | Identical |

No model architecture changes or retraining were required during inference optimization.

## Experiment 5 - Streamlit Optimization

Application-level improvements include:

- Cached model loading.
- Session-based image decoding reuse.
- Progress updates throttled to approximately 200 ms intervals.
- Mode-specific download widget keys.
- Automatic stale-result invalidation.
- Invalid upload handling.

All application optimization tests and 19 manual application checks passed.

Application-specific performance gains and peak RAM usage were not independently benchmarked.

## Benchmark Reproduction

### Prerequisites

- Installed project dependencies.
- Prepared comma10k test split.
- Compatible trained checkpoint.
- Local demonstration video.

Follow [Dataset Preparation](dataset.md) and [Model Setup](inference.md#model-setup) before benchmarking.

### Demonstration Video Setup

The original benchmark video is available from Pexels:

[Cars Traveling on Expressway](https://www.pexels.com/video/cars-traveling-on-expressway-5382495/) by 8 K.

Create the video samples directory:

```powershell
New-Item -ItemType Directory -Path datasets/video_samples -Force
```

Download the 1280 x 720 version of the video and save it as:

```text
datasets/video_samples/road_test.mp4
```

### Original Video Metadata

| Parameter | Value |
|---|---:|
| Width | 1280 |
| Height | 720 |
| Playback FPS | 24 |
| Total Frames | 818 |
| Duration | 34.08 seconds |
| Benchmark Frames | 120 |

The SHA256 checksum of the original benchmark file is:

```text
09732291425F05F54A1EE6709C94FAF4C84FBE76AF3C007993268781B2E31359
```

Verify using PowerShell:

```powershell
Get-FileHash datasets/video_samples/road_test.mp4 -Algorithm SHA256
```

Alternative download versions may have different encoding, metadata and checksums.

The original footage is excluded from the Git repository and remains subject to the [Pexels License](https://www.pexels.com/license/).

### Benchmark Commands

Benchmark configuration: `configs/optimization.yaml`

Run the optimized implementation benchmark:

```bash
python -m scripts.benchmark_inference --run-name optimized
```

Verify prediction equivalence:

```bash
python -m scripts.verify_optimization
```

Compare previously generated baseline and optimized reports:

```bash
python -m scripts.compare_benchmarks
```

The comparison requires both original benchmark reports.

The historical baseline implementation is available in Git commit `5884338`. The optimization implementation was committed in `65698e1`.

The historical baseline revision predates the final benchmark tooling. Recreating the original baseline measurements requires the compatible benchmark tooling and matching input artifacts.

Cloning the current repository alone does not recreate the recorded baseline report.

## Documentation Assets

After generating the required training plots, evaluation outputs and benchmark comparison report:

```bash
python -m scripts.prepare_documentation_assets
```

This regenerates the eight training, evaluation and optimization charts used in the documentation.

## Conclusions

The optimized pipeline achieved:

- 22.81% lower image inference latency.
- 29.56% higher image throughput.
- Up to 51.35% higher video processing throughput.
- Identical predictions on the tested samples.

Results are hardware-dependent and do not guarantee equivalent performance on other systems.

Video throughput remains below real-time 24 FPS on the tested CPU.
