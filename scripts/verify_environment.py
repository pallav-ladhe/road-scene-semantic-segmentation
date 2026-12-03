import sys
import importlib

import torch

packages = [
    "torch",
    "torchvision",
    "numpy",
    "cv2",
    "PIL",
    "albumentations",
    "matplotlib",
    "pandas",
    "streamlit",
    "tqdm",
    "yaml",
]

print(f"Python: {sys.version.split()[0]}")
print("-" * 50)

for package in packages:
    module = importlib.import_module(package)
    version = getattr(module, "__version__", "N/A")
    print(f"{package:<18} {version}")

print("-" * 50)
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CPU threads: {torch.get_num_threads()}")

x = torch.rand(1, 3, 256, 256)

print(f"Test tensor shape: {x.shape}")
print("Environment verification successful.")