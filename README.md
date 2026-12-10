
# Road Scene Semantic Segmentation

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B)
![Inference](https://img.shields.io/badge/Inference-CPU-success)

An end-to-end deep learning project for multi-class road scene semantic segmentation using a lightweight MobileNetV2 U-Net architecture, developed with PyTorch and optimized for CPU-based training and inference.

## Segmentation Demonstration

![Road Scene Semantic Segmentation](docs/assets/samples/segmentation_example.png)

Sample prediction using the trained model on the comma10k dataset.

## Key Features

- Five-class road scene semantic segmentation.
- Transfer learning and partial encoder fine-tuning.
- Route-based dataset splitting and data augmentation.
- Single-image, batch-image, and video segmentation.
- CPU-optimized inference pipeline.
- Interactive Streamlit application with downloadable results.
- Automated testing and performance benchmarking.

## Model Performance

Evaluated on 150 independent test images from the comma10k dataset.

| Metric | Result |
|---|---:|
| Mean IoU | 80.60% |
| Mean Dice Score | 88.45% |
| Pixel Accuracy | 96.01% |
| Model Parameters | 2.61M |
| Model Parameter Size | 10.09 MiB |

## CPU Inference Performance

| Metric | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| Image Latency | 68.12 ms | 52.58 ms | 22.81% reduction |
| Image Throughput | 14.68 img/s | 19.02 img/s | 29.56% |
| Video Overlay | 11.94 FPS | 16.98 FPS | 42.24% |
| Video Mask | 12.31 FPS | 18.64 FPS | 51.35% |
| Video Side-by-Side | 10.49 FPS | 14.44 FPS | 37.72% |

Benchmarked on an Intel Core i5-1135G7 CPU with 8 GB RAM and four CPU threads. Optimization preserved identical segmentation outputs on the tested samples.

## Semantic Classes

| ID | Class |
|---:|---|
| 0 | Road |
| 1 | Lane markings |
| 2 | Undrivable |
| 3 | Movable objects |
| 4 | Ego vehicle |

## Project Structure

```text
road-scene-semantic-segmentation/
├── app/                 # Streamlit application
├── configs/             # YAML configurations
├── docs/                # Documentation and visual assets
├── scripts/             # Training, inference and verification
├── src/                 # Core implementation
├── .streamlit/          # Application configuration
├── requirements.txt
└── README.md
```

## Installation

Python 3.12 is recommended.

Create and activate a virtual environment from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify the environment:

```bash
python -m scripts.verify_environment
```

Follow the [dataset setup](docs/dataset.md) and [model setup](docs/inference.md#model-setup) instructions as required.

## Quick Start

### Image Segmentation

```bash
python -m scripts.predict_image --image path/to/image.jpg
```

### Video Segmentation

```bash
python -m scripts.predict_video --video path/to/video.mp4 --mode overlay
```

Supported modes: `overlay`, `mask`, `side_by_side`.

### Streamlit Application

```bash
python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

The trained checkpoint must be available before running inference or the application.

View [application screenshots and demonstrations](docs/application.md).

## Documentation

| Document | Description |
|---|---|
| [Dataset](docs/dataset.md) | Dataset setup, preprocessing and augmentation |
| [Architecture](docs/architecture.md) | MobileNetV2 U-Net architecture |
| [Training](docs/training.md) | Training configuration and fine-tuning |
| [Evaluation](docs/evaluation.md) | Model metrics, predictions and error analysis |
| [Inference](docs/inference.md) | Model setup and inference commands |
| [Experiments](docs/experiments.md) | Training experiments and CPU optimization |
| [Application](docs/application.md) | Streamlit features, screenshots and demonstrations |
| [Testing](docs/testing.md) | Verification and regression testing |

## Limitations

- Trained using a 1,000-image subset of comma10k.
- Lane markings and small movable objects remain challenging.
- Video processing is below real-time 24 FPS on the tested CPU.
- Not validated for autonomous driving or safety-critical applications.

## Acknowledgements

- [comma10k](https://github.com/commaai/comma10k) — Dataset and image demonstration samples.
- [Pexels](https://www.pexels.com/) — Video demonstration footage.
- [PyTorch](https://pytorch.org/) and Torchvision.
- [MobileNetV2](https://arxiv.org/abs/1801.04381).
- [U-Net](https://arxiv.org/abs/1505.04597).

Third-party assets remain subject to their respective licenses. See the [dataset documentation](docs/dataset.md) and [video source attribution](docs/application.md#video-source).

## Author

Pallav Ladhe — Independent AI/ML Portfolio Project
