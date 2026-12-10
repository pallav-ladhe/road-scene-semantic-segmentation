
# Model Evaluation

[Back to README](../README.md)

## Evaluation Setup

The best fine-tuned model was evaluated on an independent test split containing 150 images.

| Parameter | Value |
|---|---|
| Model | MobileNetV2 U-Net |
| Training Run | finetuned_v2 |
| Checkpoint | best.pth |
| Checkpoint Epoch | 9 |
| Test Images | 150 |
| Test Batches | 38 |
| Evaluated Pixels | 9,830,400 |
| Evaluation Resolution | 256 x 256 |
| Device | CPU |

## Overall Test Results

| Metric | Result |
|---|---:|
| Mean IoU | 80.60% |
| Mean Dice Score | 88.45% |
| Pixel Accuracy | 96.01% |
| Test Loss | 0.1745 |
| Evaluation Time | 11.00 seconds |

## Class-Wise Results

| Class | IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|
| Road | 86.86% | 92.97% | 92.25% | 93.70% |
| Lane markings | 60.39% | 75.31% | 71.62% | 79.40% |
| Undrivable | 94.66% | 97.26% | 97.38% | 97.13% |
| Movable objects | 64.79% | 78.63% | 80.78% | 76.59% |
| Ego vehicle | 96.30% | 98.11% | 98.30% | 97.93% |

![Class-Wise Segmentation Performance](assets/results/class_metrics.png)

## Confusion Matrix

Rows represent ground-truth classes, and columns represent predicted classes.

![Confusion Matrix](assets/results/confusion_matrix.png)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](assets/results/confusion_matrix_normalized.png)

Normalization makes it easier to compare classification errors across classes with different pixel frequencies.

## Qualitative Evaluation

Representative predictions were selected from the independent test dataset.

### High-Performing Prediction

![Best Prediction Example](assets/samples/best_prediction.png)

An example selected from the best-performing test predictions.

### Challenging Prediction

![Challenging Prediction Example](assets/samples/challenging_prediction.png)

An example selected from the lowest-performing test predictions, included to demonstrate model limitations.

Both successful and challenging examples are presented to provide a balanced view of model performance.

Image samples are derived from the [comma10k dataset](https://github.com/commaai/comma10k).

## Error Analysis

The model performs particularly well on ego vehicle, undrivable regions, and road segmentation.

Lane markings and movable objects remain challenging.

Important observed errors:

- Approximately 18.2% of lane marking pixels were predicted as road.
- Approximately 19.8% of movable object pixels were predicted as undrivable regions.
- Thin lane markings and small objects may lose detail during resizing.
- Class imbalance may contribute to lower performance on minority classes.

## Validation and Test Comparison

| Metric | Result |
|---|---:|
| Best Validation Mean IoU | 81.73% |
| Test Mean IoU | 80.60% |
| Validation-Test Gap | 1.13 percentage points |

The held-out test performance is close to the best validation performance on the selected dataset subset.

## Evaluation Commands

```bash
python -m scripts.evaluate_model
python -m scripts.benchmark_model
python -m scripts.verify_evaluation
```

## Generated Evaluation Outputs

```text
outputs/evaluation/finetuned_v2/
├── evaluation_report.json
├── benchmark_report.json
├── class_metrics.png
├── confusion_matrix.png
├── confusion_matrix_normalized.png
├── sample_metrics.json
├── selected_samples.json
├── predictions/
└── verification_report.json
```

The prediction visualizations include randomly selected, best-performing, and worst-performing samples.

## Model-Only Benchmark

| Parameter | Result |
|---|---:|
| Warmup Iterations | 10 |
| Timed Iterations | 100 |
| CPU Threads | 4 |
| Mean Latency | 95.12 ms |
| Median Latency | 61.75 ms |
| P95 Latency | 257.29 ms |
| Throughput | 10.51 FPS |

This historical model-only benchmark was conducted during the evaluation phase under different measurement conditions from the later optimization benchmarks.

See [Experiments](experiments.md) for controlled before-and-after inference comparisons.

## Limitations

- Evaluation uses a 150-image test subset.
- Accuracy is measured at the configured model input resolution.
- Generalization to unfamiliar geographical regions and adverse weather has not been extensively evaluated.
- The model is not validated for safety-critical deployment.
