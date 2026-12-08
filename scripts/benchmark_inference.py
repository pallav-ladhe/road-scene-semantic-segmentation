import argparse
import hashlib
import time

import numpy as np
import torch
import yaml

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)

from src.inference import SegmentationPredictor
from src.video_inference import VideoSegmenter


def load_benchmark_config():

    path = PROJECT_ROOT / "configs/optimization.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)["benchmark"]


def load_images(predictor, count):

    config = load_config()
    root = get_dataset_root(config)

    splits = load_json(
        root / "metadata/splits.json"
    )

    filenames = splits["test"][:count]

    images = []

    for filename in filenames:

        path = root / "raw/imgs" / filename

        images.append(
            predictor.load_image(path)
        )

    return images, filenames


def summarize(values):

    return {
        "mean": round(float(np.mean(values)), 4),
        "median": round(float(np.median(values)), 4),
        "minimum": round(float(np.min(values)), 4),
        "maximum": round(float(np.max(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
    }


def prediction_signature(result):

    return {
        name: hashlib.sha256(
            result[name].tobytes()
        ).hexdigest()

        for name in ("mask", "color_mask", "overlay")
    }


def benchmark_images(predictor, images, config):

    for index in range(config["warmup_iterations"]):

        predictor.predict(
            images[index % len(images)]
        )

    timings = {
        "preprocess_ms": [],
        "inference_ms": [],
        "postprocess_ms": [],
        "total_ms": [],
        "wall_time_ms": [],
    }

    signatures = []

    for index in range(config["image_iterations"]):

        image = images[index % len(images)]

        start = time.perf_counter()

        result = predictor.predict(image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        for name, value in result["timing"].items():

            timings[name].append(value)

        timings["wall_time_ms"].append(elapsed)

        if index < len(images):

            signatures.append(
                prediction_signature(result)
            )

    statistics = {
        name: summarize(values)
        for name, values in timings.items()
    }

    mean_latency = statistics[
        "wall_time_ms"
    ]["mean"]

    return {
        "iterations": config["image_iterations"],
        "timing": statistics,
        "images_per_second": round(
            1000 / mean_latency, 4
        ),
        "prediction_signatures": signatures,
    }


def benchmark_video(
    predictor,
    config,
    output_dir,
):

    segmenter = VideoSegmenter(predictor)

    input_path = (
        PROJECT_ROOT / config["video_path"]
    )

    if not input_path.is_file():

        raise FileNotFoundError(input_path)

    results = {}

    for mode in config["video_modes"]:

        print(f"\nBenchmarking video mode: {mode}")

        output_path = (
            output_dir / f"benchmark_{mode}.mp4"
        )

        report = segmenter.process_video(
            input_path=input_path,
            output_path=output_path,
            mode=mode,
            max_frames=config["video_max_frames"],
        )

        if report["status"] != "COMPLETED":

            raise RuntimeError(
                f"Video benchmark failed: {mode}"
            )

        results[mode] = report

        print(
            f"Processing FPS: "
            f"{report['processing_fps']:.2f}"
        )

        print(
            f"Frame latency: "
            f"{report['mean_frame_latency_ms']:.2f} ms"
        )

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        required=True,
    )

    args = parser.parse_args()

    config = load_benchmark_config()

    output_dir = (
        PROJECT_ROOT
        / config["output_dir"]
        / args.run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictor = SegmentationPredictor()

    original_threads = torch.get_num_threads()

    images, filenames = load_images(
        predictor,
        config["image_samples"],
    )

    if not images:

        raise RuntimeError(
            "No benchmark images available."
        )

    print(f"Device: {predictor.device}")

    print(
        f"Checkpoint epoch: "
        f"{predictor.checkpoint_epoch}"
    )

    print(f"Benchmark images: {len(images)}")

    image_results = {}

    try:

        for threads in config["cpu_threads"]:

            torch.set_num_threads(threads)

            print(
                f"\nBenchmarking CPU threads: {threads}"
            )

            result = benchmark_images(
                predictor,
                images,
                config,
            )

            image_results[str(threads)] = result

            print(
                f"Mean image latency: "
                f"{result['timing']['wall_time_ms']['mean']:.2f} ms"
            )

            print(
                f"Images per second: "
                f"{result['images_per_second']:.2f}"
            )

        torch.set_num_threads(original_threads)

        print(
            f"\nVideo benchmark CPU threads: "
            f"{original_threads}"
        )

        video_results = benchmark_video(
            predictor,
            config,
            output_dir,
        )

    finally:

        torch.set_num_threads(original_threads)

    best_threads = min(
        image_results,
        key=lambda key: image_results[key][
            "timing"
        ]["wall_time_ms"]["mean"],
    )

    report = {
        "run_name": args.run_name,
        "device": str(predictor.device),
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "torch_version": str(torch.__version__),
        "default_cpu_threads": original_threads,
        "image_filenames": filenames,
        "image_iterations": config["image_iterations"],
        "warmup_iterations": config["warmup_iterations"],
        "image_benchmarks": image_results,
        "best_observed_image_threads": int(best_threads),
        "video_benchmarks": video_results,
        "status": "COMPLETED",
    }

    report_path = (
        output_dir / "benchmark_report.json"
    )

    save_json(report, report_path)

    print(
        f"\nBest observed image thread count: "
        f"{best_threads}"
    )

    print(f"Report: {report_path}")

    print("\nInference benchmark: COMPLETED")


if __name__ == "__main__":
    main()