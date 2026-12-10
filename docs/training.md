
# Model Training and Fine-Tuning

[Back to README](../README.md)

## Training Strategy

The model was trained in two stages:

1. Baseline training using a frozen pretrained encoder.
2. Partial encoder fine-tuning using the best baseline checkpoint.

All training was performed on a CPU.

## Training Environment

| Component | Specification |
|---|---|
| Processor | Intel Core i5-1135G7 |
| RAM | 8 GB |
| Device | CPU |
| CPU Threads | 4 |
| Python | 3.12.1 |
| PyTorch | 2.15.0+cpu |
| CUDA | Unavailable |

## Baseline Training

Run name: `baseline_v1`

| Hyperparameter | Value |
|---|---:|
| Epochs | 10 |
| Batch Size | 4 |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Trainable Parameters | 800,533 |
| Frozen Parameters | 1,811,712 |
| Random Seed | 42 |

The pretrained encoder remains frozen while the decoder learns task-specific segmentation features.

### Baseline Training Curves

![Baseline Training Curves](assets/results/baseline_training_curves.png)

The baseline validation Mean IoU increased from 71.79% to 80.31%.

The best checkpoint was obtained at epoch 10.

## Partial Encoder Fine-Tuning

Run name: `finetuned_v2`

| Hyperparameter | Value |
|---|---:|
| Source Run | baseline_v1 |
| Epochs | 10 |
| Unfrozen Encoder Stages | 1 |
| Encoder Learning Rate | 0.00001 |
| Decoder Learning Rate | 0.0001 |
| Trainable Parameters | 2,069,717 |
| Frozen Parameters | 542,528 |

The final encoder stage is fine-tuned using a smaller learning rate than the decoder.

Encoder batch normalization layers remain frozen during fine-tuning.

### Fine-Tuned Training Curves

![Fine-Tuned Training Curves](assets/results/finetuned_training_curves.png)

The best validation Mean IoU of 81.73% was achieved at epoch 9.

Training Mean IoU continued improving, while validation performance fluctuated slightly during fine-tuning.

## Loss Function

The training objective combines weighted cross-entropy loss and soft Dice loss.

```text
Total Loss = 0.5 x Weighted Cross-Entropy Loss
           + 0.5 x Dice Loss
```

Weighted cross-entropy addresses class imbalance, while Dice loss encourages better segmentation overlap.

Class weights are calculated exclusively from the training dataset.

## Learning Rate Scheduler

| Parameter | Value |
|---|---:|
| Reduction Factor | 0.5 |
| Patience | 2 |
| Minimum Learning Rate | 0.000001 |

## Early Stopping

| Parameter | Value |
|---|---:|
| Patience | 4 |
| Minimum Improvement | 0.001 |

## Training Workflow

Complete the [dataset preparation](dataset.md) before starting training.

Execute all commands from the project root.

### Model Verification

```bash
python -m scripts.verify_model
```

### Baseline Smoke Test (Optional)

```bash
python -m scripts.train_model --smoke-test
```

### Baseline Training

```bash
python -m scripts.train_model --run-name baseline_v1 --epochs 10
```

Verify the baseline training artifacts:

```bash
python -m scripts.verify_training --run-name baseline_v1
```

### Fine-Tuning Smoke Test (Optional)

```bash
python -m scripts.finetune_model --smoke-test
```

### Partial Encoder Fine-Tuning

```bash
python -m scripts.finetune_model
```

Fine-tuning uses the baseline checkpoint and the settings defined in `configs/training.yaml`.

Verify the fine-tuned model:

```bash
python -m scripts.verify_training --run-name finetuned_v2
```

### Training Visualizations

```bash
python -m scripts.plot_training --run-name baseline_v1
python -m scripts.plot_training --run-name finetuned_v2
```

## Training Results

| Stage | Best Validation Mean IoU | Best Epoch |
|---|---:|---:|
| Baseline | 80.31% | 10 |
| Fine-Tuned | 81.73% | 9 |

Fine-tuning improved validation Mean IoU by 1.42 percentage points.

The best fine-tuned checkpoint was selected for independent test evaluation.

## Training Artifacts

```text
models/
├── baseline_v1/
└── finetuned_v2/
    ├── best.pth
    ├── last.pth
    ├── history.json
    ├── run_config.json
    ├── training_summary.json
    └── verification_report.json
```

Training artifacts are excluded from the Git repository.

## Relevant Files

- `configs/training.yaml`
- `src/trainer.py`
- `src/losses.py`
- `src/metrics.py`
- `scripts/train_model.py`
- `scripts/finetune_model.py`
- `scripts/plot_training.py`

See [Evaluation](evaluation.md) for test results and [Experiments](experiments.md) for performance comparisons.
