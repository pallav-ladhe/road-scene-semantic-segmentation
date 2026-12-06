import argparse
import time

from pathlib import Path

from tqdm import tqdm

from src.dataset_utils import PROJECT_ROOT, save_json
from src.inference import (
    SegmentationPredictor,
    load_inference_config,
    save_prediction,
)


def main():

    parser = argparse.ArgumentParser(
        description="Batch road scene segmentation"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    config = load_inference_config()

    input_dir = Path(args.input)

    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    output_dir = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / config["output_dir"]
        / "batch"
    )

    images = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in config["supported_extensions"]
    )

    if args.limit is not None:

        if args.limit <= 0:
            raise ValueError("Limit must be positive.")

        images = images[:args.limit]

    if not images:
        raise ValueError("No supported images found.")

    predictor = SegmentationPredictor()

    print(f"Device: {predictor.device}")
    print(f"Images selected: {len(images)}")

    results = []
    failures = []

    start = time.perf_counter()

    for path in tqdm(images, desc="Segmenting images"):

        try:
            result = predictor.predict_file(path)

            report = save_prediction(
                result,
                output_dir / path.name,
            )

            results.append({
                "filename": path.name,
                "timing": report["timing"],
            })

        except Exception as error:

            failures.append({
                "filename": path.name,
                "error": str(error),
            })

    elapsed = time.perf_counter() - start

    completed = len(results)

    summary = {
        "total_images": len(images),
        "successful": completed,
        "failed": len(failures),
        "total_seconds": round(elapsed, 4),
        "images_per_second": round(
            completed / elapsed, 4
        ),
        "mean_inference_ms": round(
            sum(
                item["timing"]["inference_ms"]
                for item in results
            ) / completed,
            4,
        ) if completed else None,
        "results": results,
        "failures": failures,
        "status": (
            "COMPLETED"
            if not failures
            else "COMPLETED_WITH_ERRORS"
        ),
    }

    save_json(
        summary,
        output_dir / "batch_report.json",
    )

    print(f"\nSuccessful: {completed}")
    print(f"Failed: {len(failures)}")
    print(f"Total time: {elapsed:.2f}s")

    print(
        f"Throughput: "
        f"{summary['images_per_second']:.2f} images/s"
    )

    print(f"Results saved to: {output_dir.resolve()}")

    if failures:
        raise SystemExit(1)

    print("Batch segmentation: COMPLETED")


if __name__ == "__main__":
    main()