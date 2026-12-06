import cv2
import numpy as np

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)
from src.video_inference import VideoSegmenter


def create_test_video(output_path):

    config = load_config()
    root = get_dataset_root(config)

    filenames = load_json(
        root / "metadata/splits.json"
    )["test"][:3]

    width = 640
    height = 480
    fps = 10.0

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Test video creation failed.")

    frames = 0

    try:

        for filename in filenames:

            image_path = (
                root / "raw" / "imgs" / filename
            )

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Unable to read {image_path}"
                )

            image = cv2.resize(
                image,
                (width, height),
            )

            for _ in range(4):

                writer.write(image)
                frames += 1

    finally:

        writer.release()

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
    }


def verify_video(
    video_path,
    expected_width,
    expected_height,
    expected_fps,
    expected_frames,
):

    capture = cv2.VideoCapture(str(video_path))

    frames = 0

    try:

        assert capture.isOpened()

        fps = capture.get(cv2.CAP_PROP_FPS)

        assert abs(fps - expected_fps) < 0.1

        while True:

            success, frame = capture.read()

            if not success:
                break

            assert frame.shape == (
                expected_height,
                expected_width,
                3,
            )

            assert frame.dtype == np.uint8

            frames += 1

        assert frames == expected_frames

    finally:

        capture.release()

    return frames


def main():

    output_dir = (
        PROJECT_ROOT
        / "outputs/video_inference/verification"
    )

    input_path = output_dir / "test_input.mp4"

    metadata = create_test_video(input_path)

    verify_video(
        input_path,
        metadata["width"],
        metadata["height"],
        metadata["fps"],
        metadata["frames"],
    )

    print("Test video creation: PASSED")

    segmenter = VideoSegmenter()

    assert not segmenter.predictor.model.training

    print("Model loading: PASSED")

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    for mode in segmenter.config["supported_modes"]:

        output, timing = segmenter.process_frame(
            frame,
            mode,
        )

        expected_width = (
            1280 if mode == "side_by_side" else 640
        )

        assert output.shape == (
            480,
            expected_width,
            3,
        )

        assert output.dtype == np.uint8

        assert all(
            value >= 0
            for value in timing.values()
        )

        print(f"Frame processing ({mode}): PASSED")

    results = {}

    for mode in segmenter.config["supported_modes"]:

        output_path = output_dir / f"{mode}.mp4"

        report = segmenter.process_video(
            input_path=input_path,
            output_path=output_path,
            mode=mode,
        )

        expected_width = (
            metadata["width"] * 2
            if mode == "side_by_side"
            else metadata["width"]
        )

        verified_frames = verify_video(
            output_path,
            expected_width,
            metadata["height"],
            metadata["fps"],
            metadata["frames"],
        )

        assert report["status"] == "COMPLETED"

        assert report["processed_frames"] == verified_frames

        assert report["processing_fps"] > 0

        assert report["mean_frame_latency_ms"] > 0

        report_path = output_path.with_name(
            f"{output_path.stem}_report.json"
        )

        assert report_path.is_file()

        results[mode] = {
            "frames": verified_frames,
            "processing_fps": report["processing_fps"],
            "status": "PASSED",
        }

        print(f"Video inference ({mode}): PASSED")

    limited_path = output_dir / "limited.mp4"

    report = segmenter.process_video(
        input_path=input_path,
        output_path=limited_path,
        max_frames=5,
    )

    verify_video(
        limited_path,
        metadata["width"],
        metadata["height"],
        metadata["fps"],
        5,
    )

    assert report["processed_frames"] == 5

    print("Frame limit handling: PASSED")

    invalid_input_rejected = False

    try:

        segmenter.process_video(
            input_path=output_dir / "missing.mp4",
            output_path=output_dir / "invalid.mp4",
        )

    except FileNotFoundError:

        invalid_input_rejected = True

    assert invalid_input_rejected

    print("Invalid input handling: PASSED")

    invalid_mode_rejected = False

    try:

        segmenter.process_frame(
            frame,
            mode="invalid",
        )

    except ValueError:

        invalid_mode_rejected = True

    assert invalid_mode_rejected

    print("Invalid mode handling: PASSED")

    verification_report = {
        "device": str(segmenter.predictor.device),
        "checkpoint_epoch": (
            segmenter.predictor.checkpoint_epoch
        ),
        "test_video": metadata,
        "output_modes": results,
        "model_loading": "PASSED",
        "frame_processing": "PASSED",
        "resolution_verification": "PASSED",
        "fps_verification": "PASSED",
        "frame_count_verification": "PASSED",
        "performance_verification": "PASSED",
        "frame_limit_handling": "PASSED",
        "invalid_input_handling": "PASSED",
        "invalid_mode_handling": "PASSED",
        "status": "PASSED",
    }

    save_json(
        verification_report,
        output_dir / "verification_report.json",
    )

    print("\nVideo inference verification: PASSED")


if __name__ == "__main__":
    main()