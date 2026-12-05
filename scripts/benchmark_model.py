
import time

import numpy as np
import torch

from src.dataset_utils import (
    PROJECT_ROOT,
    save_json,
)

from src.dataset import RoadSceneDataset

from src.evaluator import (
    load_evaluation_config,
    load_evaluation_model,
)


@torch.inference_mode()
def main():
    config = load_evaluation_config()
    settings = config["benchmark"]

    torch.set_num_threads(config["cpu_threads"])

    device = torch.device(config["device"])

    model, _ = load_evaluation_model(config)

    dataset = RoadSceneDataset(split="test")

    warmup = settings["warmup_iterations"]
    iterations = settings["timed_iterations"]

    image, _ = dataset[0]
    image = image.unsqueeze(0).to(device)

    print(f"Device: {device}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Warmup iterations: {warmup}")
    print(f"Timed iterations: {iterations}")

    for _ in range(warmup):
        model(image)

    times = []

    for index in range(iterations):
        image, _ = dataset[index % len(dataset)]

        image = image.unsqueeze(0).to(device)

        start = time.perf_counter()

        logits = model(image)

        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

        assert torch.isfinite(logits).all()

    times = np.asarray(times)

    mean_ms = float(times.mean())

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    tensor_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )

    report = {
        "run_name": config["run_name"],
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "batch_size": 1,
        "input_shape": list(image.shape),
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "mean_latency_ms": round(mean_ms, 4),
        "median_latency_ms": round(
            float(np.median(times)), 4
        ),
        "min_latency_ms": round(
            float(times.min()), 4
        ),
        "max_latency_ms": round(
            float(times.max()), 4
        ),
        "p95_latency_ms": round(
            float(np.percentile(times, 95)), 4
        ),
        "model_only_fps": round(1000 / mean_ms, 4),
        "total_parameters": total_parameters,
        "model_tensor_size_mib": round(
            tensor_bytes / (1024 ** 2), 4
        ),
        "status": "COMPLETED",
    }

    output_dir = PROJECT_ROOT / config["output_dir"]

    save_json(
        report,
        output_dir / "benchmark_report.json",
    )

    print("\nCPU inference benchmark:")

    print(f"Mean latency: {mean_ms:.2f} ms")

    print(
        f"Median latency: "
        f"{report['median_latency_ms']:.2f} ms"
    )

    print(
        f"P95 latency: "
        f"{report['p95_latency_ms']:.2f} ms"
    )

    print(
        f"Model-only FPS: "
        f"{report['model_only_fps']:.2f}"
    )

    print(f"Parameters: {total_parameters:,}")

    print(
        f"Model tensor size: "
        f"{report['model_tensor_size_mib']:.2f} MiB"
    )

    print("Benchmark: COMPLETED")


if __name__ == "__main__":
    main()
