import io
import json
import tempfile

from pathlib import Path

import cv2
import numpy as np
import streamlit

from PIL import Image
from streamlit.testing.v1 import AppTest

from app.utils import (
    load_predictor,
    decode_image,
    image_to_bytes,
    report_to_bytes,
    validate_upload,
    upload_key,
)

from app.video_page import run_video_segmentation

from src.dataset_utils import (
    PROJECT_ROOT,
    save_json,
)


class TestUpload(io.BytesIO):

    def __init__(self, data, name):

        super().__init__(data)

        self.name = name
        self.size = len(data)


def verify_image(predictor, lock):

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    image[:, :, 0] = 120

    data = image_to_bytes(image)

    uploaded = TestUpload(data, "test.png")

    validate_upload(uploaded)

    assert len(upload_key(uploaded)) == 64

    decoded = decode_image(uploaded)

    assert np.array_equal(decoded, image)

    with lock:
        result = predictor.predict(decoded)

    assert result["mask"].shape == (480, 640)

    assert result["color_mask"].shape == image.shape

    assert result["overlay"].shape == image.shape

    for name in ("mask", "color_mask", "overlay"):

        encoded = image_to_bytes(result[name])

        with Image.open(io.BytesIO(encoded)) as output:

            assert np.array_equal(
                np.array(output),
                result[name],
            )

    report = {
        "timing": result["timing"],
        "class_distribution": result["class_distribution"],
    }

    assert json.loads(report_to_bytes(report)) == report

    print("Image segmentation and downloads: PASSED")


def verify_video(predictor, lock):

    input_path = (
        PROJECT_ROOT
        / "outputs/video_inference/verification/test_input.mp4"
    )

    if not input_path.is_file():

        raise FileNotFoundError(
            "Run scripts.verify_video_inference first."
        )

    uploaded = TestUpload(
        input_path.read_bytes(),
        "test_input.mp4",
    )

    progress_updates = []

    def update_progress(processed, total):

        progress_updates.append(processed)

    result = run_video_segmentation(
        uploaded=uploaded,
        predictor=predictor,
        lock=lock,
        mode="overlay",
        max_frames=5,
        progress_callback=update_progress,
    )

    report = result["report"]

    assert report["status"] == "COMPLETED"

    assert report["processed_frames"] == 5

    assert progress_updates == [1, 2, 3, 4, 5]

    assert result["video"]

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "output.mp4"

        path.write_bytes(result["video"])

        capture = cv2.VideoCapture(str(path))

        frames = 0

        try:

            assert capture.isOpened()

            while True:

                success, frame = capture.read()

                if not success:
                    break

                assert frame.shape == (480, 640, 3)

                frames += 1

        finally:

            capture.release()

        assert frames == 5

    print("Video segmentation and download: PASSED")
    print("Video progress callback: PASSED")


def verify_invalid_upload():

    uploaded = TestUpload(b"", "empty.png")

    try:

        validate_upload(uploaded)

    except ValueError:

        print("Invalid upload handling: PASSED")

        return

    raise AssertionError("Empty upload was accepted.")


def verify_ui():

    path = PROJECT_ROOT / "app/streamlit_app.py"

    app = AppTest.from_file(
        str(path),
        default_timeout=60,
    ).run()

    assert not app.exception

    assert any(
        title.value == "Road Scene Semantic Segmentation"
        for title in app.title
    )

    assert any(
        header.value == "Image Segmentation"
        for header in app.header
    )

    print("Image page rendering: PASSED")

    app.radio[0].set_value("Video").run()

    assert not app.exception

    assert any(
        header.value == "Video Segmentation"
        for header in app.header
    )

    print("Video page rendering: PASSED")


def main():

    print(f"Streamlit version: {streamlit.__version__}")

    predictor, lock = load_predictor()

    cached_predictor, cached_lock = load_predictor()

    assert predictor is cached_predictor
    assert lock is cached_lock
    assert not predictor.model.training

    print("Cached model loading: PASSED")

    verify_image(predictor, lock)

    verify_video(predictor, lock)

    verify_invalid_upload()

    verify_ui()

    report = {
        "streamlit_version": streamlit.__version__,
        "device": str(predictor.device),
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "model_caching": "PASSED",
        "image_segmentation": "PASSED",
        "image_downloads": "PASSED",
        "video_segmentation": "PASSED",
        "video_download": "PASSED",
        "progress_callback": "PASSED",
        "invalid_upload_handling": "PASSED",
        "image_page_rendering": "PASSED",
        "video_page_rendering": "PASSED",
        "status": "PASSED",
    }

    save_json(
        report,
        PROJECT_ROOT
        / "outputs/app_verification/verification_report.json",
    )

    print("\nApplication verification: PASSED")


if __name__ == "__main__":
    main()