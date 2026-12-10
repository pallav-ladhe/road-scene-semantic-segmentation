
# Testing and Verification

[Back to README](../README.md)

## Testing Strategy

The project uses phase-based verification, automated regression checks, numerical validation and manual application testing.

## Verification Environment

| Component | Specification |
|---|---|
| Operating System | Windows |
| Processor | Intel Core i5-1135G7 |
| RAM | 8 GB |
| Python | 3.12.1 |
| PyTorch | 2.15.0+cpu |
| Device | CPU |
| CPU Threads | 4 |
| CUDA | Unavailable |

## Environment Verification

Run all commands from the project root.

```bash
python -m pip check
python -m compileall -q src scripts app
python -m scripts.verify_environment
```

These commands verify dependency compatibility, Python compilation and the execution environment.

## Verification Prerequisites

Different verification scripts require different local artifacts.

| Verification | Required Artifacts |
|---|---|
| Environment | Installed dependencies |
| DataLoader | Prepared dataset and class weights |
| Model | Model configuration and prepared dataset for real-batch checks |
| Training | Saved training runs |
| Evaluation | Saved checkpoint and evaluation artifacts |
| Image Inference | Saved checkpoint and test samples |
| Video Inference | Saved checkpoint and test samples |
| Optimization | Saved checkpoint, test samples and demonstration video |
| Application | Saved checkpoint and generated verification inputs |

Prepare the required artifacts using:

- [Dataset Preparation](dataset.md)
- [Model Training](training.md)
- [Model Setup](inference.md#model-setup)
- [Benchmark Reproduction](experiments.md#benchmark-reproduction)

## Dataset and DataLoader Verification

```bash
python -m scripts.inspect_dataset
python -m scripts.verify_dataloader
```

Verification covers image-mask correspondence, valid labels, dataset dimensions, tensor shapes and class distributions.

## Model Verification

```bash
python -m scripts.verify_model
```

Verification covers model initialization, parameter counts, feature shapes, output dimensions, forward propagation and loss calculation.

## Training Verification

```bash
python -m scripts.verify_training --run-name baseline_v1
python -m scripts.verify_training --run-name finetuned_v2
```

These commands verify existing training artifacts and model checkpoints. They do not retrain the model.

Both completed training runs passed verification.

## Evaluation Verification

```bash
python -m scripts.verify_evaluation
```

The evaluation verification checks existing test metrics, reports and prediction artifacts.

Generate the evaluation outputs before running this verification.

## Image and Video Inference Verification

```bash
python -m scripts.verify_inference
python -m scripts.verify_video_inference
```

Verification covers:

- Output image and mask dimensions.
- Valid predicted class IDs.
- Class distribution calculations.
- Video visualization modes.
- Frame processing limits.
- Input validation and error handling.
- Generated output files and reports.

Video inference verification also generates a small test video used by subsequent application checks.

Run video inference verification before application verification.

## Dataset-Independent Inference

The trained predictor was tested while the comma10k dataset directory was temporarily unavailable.

Verification results:

| Check | Result |
|---|---|
| Checkpoint Loading | Passed |
| Checkpoint Epoch | 9 |
| Synthetic Input Resolution | 640 x 480 |
| Class-ID Mask Dimensions | Passed |
| Color Mask Dimensions | Passed |
| Overlay Dimensions | Passed |
| Original Dataset Directory Restoration | Passed |

This confirms that the predictor can execute without access to the training dataset.

## Optimization Regression Verification

```bash
python -m scripts.verify_optimization
```

| Verification | Result |
|---|---|
| Test Image Comparisons | 5/5 passed |
| Image Prediction Signatures | Identical |
| Video Frame Comparisons | 10/10 passed |
| Video Visualization Comparisons | 30/30 passed |
| Output Metadata | Identical |

The results establish output equivalence for the tested samples.

## Application Verification

```bash
python -m scripts.verify_app
python -m scripts.verify_app_optimization
```

Automated verification covers application initialization, image and video workflows, upload validation, state management, download preparation and optimization behavior.

## Manual Application Testing

| Category | Checks | Status |
|---|---:|---|
| Image Segmentation | 6 | Passed |
| Video Segmentation | 9 | Passed |
| Application Stability | 4 | Passed |
| Total | 19 | Passed |

Manual testing included actual browser interaction and file downloads.

## Documentation Verification

The project documentation was checked for:

- Local Markdown links.
- PNG asset integrity.
- Referenced and unused documentation assets.
- Git exclusions for datasets, checkpoints and generated outputs.

All 16 documentation images passed file integrity verification and are referenced in the Markdown documentation.

## Testing Limitations

- Verification was performed on the original Windows CPU environment.
- Dependency installation was checked using a pip dry run, but a complete fresh installation has not been independently tested.
- Cross-platform compatibility has not been comprehensively tested.
- Benchmark results may vary across hardware and software environments.
- Regression verification covers selected samples rather than every possible input.
- Peak application memory usage has not been benchmarked.
- Public checkpoint availability depends on redistribution permissions.

The project is intended for research, education and portfolio demonstration rather than safety-critical deployment.
