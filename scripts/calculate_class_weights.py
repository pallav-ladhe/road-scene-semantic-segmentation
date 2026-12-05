
import numpy as np

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)
from src.transforms import load_training_config


def main():
    config = load_config()
    training_config = load_training_config()
    root = get_dataset_root(config)

    report = load_json(
        root / "metadata/verification_report.json"
    )

    if report["status"] != "PASSED":
        raise ValueError("Dataset verification failed.")

    counts = np.array(
        report["train"]["class_pixels"],
        dtype=np.float64,
    )

    if np.any(counts <= 0):
        raise ValueError("Missing training class.")

    frequencies = counts / counts.sum()

    method = training_config["class_weights"]["method"]

    if method != "inverse_sqrt_frequency":
        raise ValueError(f"Unsupported method: {method}")

    weights = 1.0 / np.sqrt(frequencies)
    weights /= weights.mean()

    result = {
        "method": method,
        "source": "training_split",
        "class_weights": weights.tolist(),
        "classes": {},
    }

    print("Training class weights:\n")

    for i, weight in enumerate(weights):
        name = config["classes"][i]["name"]

        result["classes"][name] = {
            "class_id": i,
            "pixels": int(counts[i]),
            "frequency": float(frequencies[i]),
            "weight": float(weight),
        }

        print(
            f"{name:20s}: "
            f"{frequencies[i] * 100:7.4f}% "
            f"| Weight: {weight:.4f}"
        )

    save_json(
        result,
        root / "metadata/class_weights.json",
    )

    print("\nClass weights saved successfully.")


if __name__ == "__main__":
    main()
