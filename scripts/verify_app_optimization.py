import io
import json

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from PIL import Image

from app.utils import (
    clear_state,
    sync_state,
    get_decoded_image,
    create_progress_callback,
    load_predictor,
)

from app.video_page import (
    VIDEO_MODES,
    run_video_segmentation,
    render_video_downloads,
)

from src.dataset_utils import (
    PROJECT_ROOT,
    save_json,
)


class TestUpload(io.BytesIO):

    def __init__(self, data, name):

        super().__init__(data)

        self.name = name
        self.size = len(data)


def create_test_image(value):

    image = np.full(
        (480, 640, 3),
        value,
        dtype=np.uint8,
    )

    buffer = io.BytesIO()

    Image.fromarray(image).save(
        buffer,
        format="PNG",
    )

    return TestUpload(
        buffer.getvalue(),
        f"image_{value}.png",
    )


def verify_session_state():

    state = {
        "video_settings": ("file1", "overlay", 30),
        "video_result": {"status": "COMPLETED"},
    }

    changed = sync_state(
        state,
        "video_settings",
        ("file1", "overlay", 30),
        "video_result",
    )

    assert not changed

    assert "video_result" in state

    changed = sync_state(
        state,
        "video_settings",
        ("file1", "mask", 30),
        "video_result",
    )

    assert changed

    assert "video_result" not in state

    state["video_result"] = {"status": "COMPLETED"}

    sync_state(
        state,
        "video_settings",
        ("file1", "mask", 60),
        "video_result",
    )

    assert "video_result" not in state

    state["video_result"] = {"status": "COMPLETED"}

    sync_state(
        state,
        "video_settings",
        ("file2", "mask", 60),
        "video_result",
    )

    assert "video_result" not in state

    clear_state(
        state,
        "video_settings",
        "video_result",
    )

    assert not state

    print("Session-state invalidation: PASSED")


def verify_image_cache():

    state = {}

    first_upload = create_test_image(100)

    first_image = get_decoded_image(
        first_upload,
        state,
    )

    second_image = get_decoded_image(
        first_upload,
        state,
    )

    assert first_image is second_image

    assert first_image.shape == (480, 640, 3)

    state["image_result"] = {"status": "COMPLETED"}

    new_upload = create_test_image(200)

    new_image = get_decoded_image(
        new_upload,
        state,
    )

    assert new_image is not first_image

    assert np.all(new_image == 200)

    assert "image_result" not in state

    clear_state(
        state,
        "image_key",
        "decoded_image",
        "image_result",
    )

    assert not state

    print("Image decoding reuse: PASSED")

    print("Image replacement and cleanup: PASSED")


def verify_invalid_uploads():

    invalid_uploads = [
        TestUpload(b"", "empty.png"),
        TestUpload(b"invalid image data", "corrupted.png"),
    ]

    for uploaded in invalid_uploads:

        try:

            get_decoded_image(uploaded, {})

        except (ValueError, OSError):

            continue

        raise AssertionError(
            f"Invalid upload was accepted: {uploaded.name}"
        )

    print("Invalid and corrupted image handling: PASSED")


def verify_progress_callback():

    updates = []

    timestamps = iter([
        0.00,
        0.05,
        0.10,
        0.25,
        0.30,
    ])

    callback = create_progress_callback(
        update=lambda processed, total: updates.append(
            (processed, total)
        ),
        interval=0.2,
        clock=lambda: next(timestamps),
    )

    for frame in range(1, 6):

        callback(frame, 5)

    assert updates == [
        (1, 5),
        (4, 5),
        (5, 5),
    ]

    print("Progress throttling: PASSED")

    print("Final progress update: PASSED")


def verify_download_payloads(result, mode):

    with (
        patch(
            "app.video_page.st.columns",
            return_value=[
                nullcontext(),
                nullcontext(),
            ],
        ),
        patch(
            "streamlit.download_button"
        ) as download_button,
    ):

        render_video_downloads(
            result,
            mode,
        )

        assert download_button.call_count == 2

        video_call = (
            download_button.call_args_list[0].kwargs
        )

        report_call = (
            download_button.call_args_list[1].kwargs
        )

        assert video_call["mime"] == "video/mp4"

        assert report_call["mime"] == "application/json"

        assert video_call["file_name"] == (
            f"segmented_{mode}.mp4"
        )

        assert report_call["file_name"] == (
            f"video_segmentation_report_{mode}.json"
        )

        assert video_call["key"] != report_call["key"]

        assert video_call["data"] == result["video"]

        assert video_call["on_click"] == "ignore"

        assert report_call["on_click"] == "ignore"

        decoded_report = json.loads(
            report_call["data"].decode("utf-8")
        )

        assert decoded_report == result["report"]

    return {
        "video_filename": video_call["file_name"],
        "report_filename": report_call["file_name"],
        "video_key": video_call["key"],
        "report_key": report_call["key"],
        "status": "PASSED",
    }


def verify_video_modes(predictor, lock):

    video_path = (
        PROJECT_ROOT
        / "outputs/video_inference/verification/test_input.mp4"
    )

    if not video_path.is_file():

        raise FileNotFoundError(
            "Test video missing. Run "
            "python -m scripts.verify_video_inference first."
        )

    video_data = video_path.read_bytes()

    results = {}

    download_keys = set()

    for mode in VIDEO_MODES.values():

        uploaded = TestUpload(
            video_data,
            video_path.name,
        )

        progress_updates = []

        callback = create_progress_callback(
            lambda processed, total: progress_updates.append(
                (processed, total)
            )
        )

        result = run_video_segmentation(
            uploaded=uploaded,
            predictor=predictor,
            lock=lock,
            mode=mode,
            max_frames=5,
            progress_callback=callback,
        )

        report = result["report"]

        assert report["status"] == "COMPLETED"

        assert report["processed_frames"] == 5

        assert report["mode"] == mode

        assert result["video"]

        assert progress_updates[-1][0] == 5

        download_result = verify_download_payloads(
            result,
            mode,
        )

        for key in (
            download_result["video_key"],
            download_result["report_key"],
        ):

            assert key not in download_keys

            download_keys.add(key)

        results[mode] = {
            "processed_frames": report["processed_frames"],
            "output_metadata": report["output_metadata"],
            "downloads": download_result,
            "status": "PASSED",
        }

        print(f"Video processing ({mode}): PASSED")

        print(f"Download payloads ({mode}): PASSED")

    assert len(download_keys) == 6

    print("Unique download widget keys: PASSED")

    return results


def main():

    print("Verifying application optimizations...\n")

    verify_session_state()

    verify_image_cache()

    verify_invalid_uploads()

    verify_progress_callback()

    predictor, lock = load_predictor()

    second_predictor, second_lock = load_predictor()

    assert predictor is second_predictor

    assert lock is second_lock

    print("Cached model reuse: PASSED")

    video_results = verify_video_modes(
        predictor,
        lock,
    )

    report = {
        "device": str(predictor.device),
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "session_state_invalidation": "PASSED",
        "image_decoding_reuse": "PASSED",
        "image_state_cleanup": "PASSED",
        "invalid_upload_handling": "PASSED",
        "progress_throttling": "PASSED",
        "cached_model_reuse": "PASSED",
        "unique_download_keys": "PASSED",
        "video_modes": video_results,
        "status": "PASSED",
    }

    report_path = (
        PROJECT_ROOT
        / "outputs/optimization/app_verification_report.json"
    )

    save_json(report, report_path)

    print(f"\nReport: {report_path}")

    print("\nApplication optimization verification: PASSED")


if __name__ == "__main__":
    main()