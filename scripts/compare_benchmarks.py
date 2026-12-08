import argparse

from src.dataset_utils import (
    PROJECT_ROOT,
    load_json,
    save_json,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs/optimization"


def percentage_reduction(before, after):

    return round(
        (before - after) / before * 100,
        4,
    )


def percentage_improvement(before, after):

    return round(
        (after - before) / before * 100,
        4,
    )


def compare_images(baseline, optimized):

    results = {}

    for threads, before in baseline.items():

        after = optimized[threads]

        before_latency = before[
            "timing"
        ]["wall_time_ms"]["mean"]

        after_latency = after[
            "timing"
        ]["wall_time_ms"]["mean"]

        before_postprocess = before[
            "timing"
        ]["postprocess_ms"]["mean"]

        after_postprocess = after[
            "timing"
        ]["postprocess_ms"]["mean"]

        signatures_match = (
            before["prediction_signatures"]
            == after["prediction_signatures"]
        )

        results[threads] = {
            "baseline_latency_ms": before_latency,
            "optimized_latency_ms": after_latency,
            "latency_reduction_percent": percentage_reduction(
                before_latency,
                after_latency,
            ),
            "baseline_postprocess_ms": before_postprocess,
            "optimized_postprocess_ms": after_postprocess,
            "postprocess_reduction_percent": percentage_reduction(
                before_postprocess,
                after_postprocess,
            ),
            "baseline_images_per_second": before[
                "images_per_second"
            ],
            "optimized_images_per_second": after[
                "images_per_second"
            ],
            "throughput_improvement_percent": percentage_improvement(
                before["images_per_second"],
                after["images_per_second"],
            ),
            "prediction_signatures_match": signatures_match,
        }

    return results


def compare_videos(baseline, optimized):

    results = {}

    for mode, before in baseline.items():

        after = optimized[mode]

        if before["input_metadata"] != after["input_metadata"]:
            raise ValueError("Input video metadata mismatch.")

        if before["output_metadata"] != after["output_metadata"]:
            raise ValueError("Output video metadata mismatch.")

        before_fps = before["processing_fps"]
        after_fps = after["processing_fps"]

        before_latency = before["mean_frame_latency_ms"]
        after_latency = after["mean_frame_latency_ms"]

        before_postprocess = before[
            "mean_prediction_timing"
        ]["postprocess_ms"]

        after_postprocess = after[
            "mean_prediction_timing"
        ]["postprocess_ms"]

        results[mode] = {
            "baseline_fps": before_fps,
            "optimized_fps": after_fps,
            "fps_improvement_percent": percentage_improvement(
                before_fps,
                after_fps,
            ),
            "baseline_latency_ms": before_latency,
            "optimized_latency_ms": after_latency,
            "latency_reduction_percent": percentage_reduction(
                before_latency,
                after_latency,
            ),
            "baseline_postprocess_ms": before_postprocess,
            "optimized_postprocess_ms": after_postprocess,
            "postprocess_reduction_percent": percentage_reduction(
                before_postprocess,
                after_postprocess,
            ),
            "output_metadata_match": True,
        }

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline",
        default="baseline",
    )

    parser.add_argument(
        "--optimized",
        default="optimized",
    )

    args = parser.parse_args()

    baseline = load_json(
        OUTPUT_DIR
        / args.baseline
        / "benchmark_report.json"
    )

    optimized = load_json(
        OUTPUT_DIR
        / args.optimized
        / "benchmark_report.json"
    )

    for report in (baseline, optimized):

        if report["status"] != "COMPLETED":

            raise ValueError(
                "Benchmark report is incomplete."
            )

    for key in (
        "device",
        "checkpoint_epoch",
        "torch_version",
        "default_cpu_threads",
        "image_filenames",
        "image_iterations",
        "warmup_iterations",
    ):

        if baseline[key] != optimized[key]:

            raise ValueError(
                f"Benchmark configuration mismatch: {key}"
            )

    image_results = compare_images(
        baseline["image_benchmarks"],
        optimized["image_benchmarks"],
    )

    video_results = compare_videos(
        baseline["video_benchmarks"],
        optimized["video_benchmarks"],
    )

    equivalent = all(
        result["prediction_signatures_match"]
        for result in image_results.values()
    )

    print("\nIMAGE BENCHMARK COMPARISON")

    for threads, result in image_results.items():

        print(f"\nCPU threads: {threads}")

        print(
            f"Baseline latency: "
            f"{result['baseline_latency_ms']:.2f} ms"
        )

        print(
            f"Optimized latency: "
            f"{result['optimized_latency_ms']:.2f} ms"
        )

        print(
            f"Latency reduction: "
            f"{result['latency_reduction_percent']:.2f}%"
        )

        print(
            f"Prediction equivalence: "
            f"{result['prediction_signatures_match']}"
        )

    print("\nVIDEO BENCHMARK COMPARISON")

    for mode, result in video_results.items():

        print(f"\nMode: {mode}")

        print(
            f"Baseline FPS: "
            f"{result['baseline_fps']:.2f}"
        )

        print(
            f"Optimized FPS: "
            f"{result['optimized_fps']:.2f}"
        )

        print(
            f"FPS improvement: "
            f"{result['fps_improvement_percent']:.2f}%"
        )

        print(
            f"Latency reduction: "
            f"{result['latency_reduction_percent']:.2f}%"
        )

    report = {
        "baseline_run": args.baseline,
        "optimized_run": args.optimized,
        "image_comparison": image_results,
        "video_comparison": video_results,
        "image_prediction_equivalence": equivalent,
        "status": (
            "PASSED"
            if equivalent
            else "REQUIRES_REVIEW"
        ),
    }

    save_json(
        report,
        OUTPUT_DIR / "comparison_report.json",
    )

    print(
        f"\nPrediction equivalence: {equivalent}"
    )

    print(f"Comparison status: {report['status']}")

    if not equivalent:
        raise SystemExit(1)


if __name__ == "__main__":
    main()