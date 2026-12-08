import cv2
import numpy as np

from src.dataset_utils import (
    PROJECT_ROOT,
    save_json,
)

from src.inference import SegmentationPredictor

from src.video_inference import VideoSegmenter

from scripts.benchmark_inference import (
    load_benchmark_config,
    load_images,
    prediction_signature,
)


def reference_prediction(predictor, image):

    height, width = image.shape[:2]

    tensor = predictor.preprocess(image)

    small_mask = predictor.predict_mask(tensor)

    mask = cv2.resize(
        small_mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    color_mask = predictor.palette[mask]

    overlay = cv2.addWeighted(
        image,
        1.0 - predictor.alpha,
        color_mask,
        predictor.alpha,
        0,
    )

    counts = np.bincount(
        mask.ravel(),
        minlength=len(predictor.classes),
    )

    distribution = {
        predictor.classes[i]["name"]: {
            "pixels": int(count),
            "percentage": round(
                count / mask.size * 100,
                4,
            ),
        }

        for i, count in enumerate(counts)
    }

    return {
        "mask": mask,
        "color_mask": color_mask,
        "overlay": overlay,
        "class_distribution": distribution,
    }


def verify_images(predictor, images):

    for index, image in enumerate(images):

        reference = reference_prediction(
            predictor,
            image,
        )

        optimized = predictor.predict(image)

        assert prediction_signature(reference) == (
            prediction_signature(optimized)
        )

        assert reference["class_distribution"] == (
            optimized["class_distribution"]
        )

        reduced = predictor.predict(
            image,
            include_statistics=False,
            include_overlay=False,
        )

        assert "class_distribution" not in reduced

        assert "overlay" not in reduced

        assert np.array_equal(
            reference["mask"],
            reduced["mask"],
        )

        assert np.array_equal(
            reference["color_mask"],
            reduced["color_mask"],
        )

        print(
            f"Image {index + 1} equivalence: PASSED"
        )

    print("Optional output generation: PASSED")


def verify_video_frames(predictor, config):

    video_path = PROJECT_ROOT / config["video_path"]

    capture = cv2.VideoCapture(str(video_path))

    segmenter = VideoSegmenter(predictor)

    verified = 0

    try:

        assert capture.isOpened()

        metadata = segmenter.get_metadata(capture)

        frame_count = metadata["frame_count"]

        if frame_count <= 0:

            raise ValueError(
                "Video frame count is unavailable."
            )

        indices = np.linspace(
            0,
            frame_count - 1,
            min(10, frame_count),
            dtype=int,
        )

        for index in indices:

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index),
            )

            success, frame = capture.read()

            assert success

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            reference = reference_prediction(
                predictor,
                rgb,
            )

            reference_outputs = {
                "overlay": reference["overlay"],
                "mask": reference["color_mask"],
                "side_by_side": np.concatenate(
                    (rgb, reference["overlay"]),
                    axis=1,
                ),
            }

            for mode, expected in reference_outputs.items():

                expected = cv2.cvtColor(
                    expected,
                    cv2.COLOR_RGB2BGR,
                )

                optimized, timing = segmenter.process_frame(
                    frame,
                    mode,
                )

                assert optimized.shape == expected.shape

                assert np.array_equal(
                    optimized,
                    expected,
                ), f"Frame {index}, mode {mode} mismatch"

                assert all(
                    value >= 0
                    for value in timing.values()
                )

            verified += 1

            print(
                f"Video frame {index}: "
                "all three modes PASSED"
            )

    finally:

        capture.release()

    return verified


def main():

    config = load_benchmark_config()

    predictor = SegmentationPredictor()

    images, filenames = load_images(
        predictor,
        config["image_samples"],
    )

    assert images

    print("Verifying optimized image inference...\n")

    verify_images(predictor, images)

    print("\nVerifying optimized video inference...\n")

    verified_frames = verify_video_frames(
        predictor,
        config,
    )

    report = {
        "device": str(predictor.device),
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "verified_images": len(images),
        "image_filenames": filenames,
        "verified_video_frames": verified_frames,
        "verified_video_outputs": verified_frames * 3,
        "image_prediction_equivalence": "PASSED",
        "class_distribution_equivalence": "PASSED",
        "optional_output_generation": "PASSED",
        "video_frame_equivalence": "PASSED",
        "status": "PASSED",
    }

    save_json(
        report,
        PROJECT_ROOT
        / "outputs/optimization/verification_report.json",
    )

    print("\nOptimization verification: PASSED")


if __name__ == "__main__":
    main()