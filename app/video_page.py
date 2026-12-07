import tempfile

from pathlib import Path

import cv2
import streamlit as st

from src.video_inference import VideoSegmenter

from app.utils import (
    MAX_VIDEO_FRAMES,
    validate_upload,
    upload_key,
    render_report_download,
)


VIDEO_MODES = {
    "Segmentation Overlay": "overlay",
    "Color Mask": "mask",
    "Side-by-Side Comparison": "side_by_side",
}


def run_video_segmentation(
    uploaded,
    predictor,
    lock,
    mode,
    max_frames,
    progress_callback,
):

    validate_upload(uploaded)

    suffix = Path(uploaded.name).suffix.lower()

    with tempfile.TemporaryDirectory(
        prefix="road_segmentation_"
    ) as directory:

        directory = Path(directory)

        input_path = directory / f"input{suffix}"
        output_path = directory / "segmented.mp4"

        with input_path.open("wb") as file:
            file.write(uploaded.getbuffer())

        segmenter = VideoSegmenter(predictor)

        capture = cv2.VideoCapture(str(input_path))

        try:

            if not capture.isOpened():
                raise ValueError("Unable to open video.")

            metadata = segmenter.get_metadata(capture)

        finally:

            capture.release()

        if metadata["width"] * metadata["height"] > 1920 * 1080:

            raise ValueError(
                "Video resolution exceeds the "
                "supported pixel limit of 1920 × 1080."
            )

        with lock:

            report = segmenter.process_video(
                input_path=input_path,
                output_path=output_path,
                mode=mode,
                max_frames=max_frames,
                progress_callback=progress_callback,
            )

        video_bytes = output_path.read_bytes()

        report["input_video"] = uploaded.name
        report["output_video"] = "segmented.mp4"

        return {
            "video": video_bytes,
            "report": report,
        }


def render_video_page(predictor, lock):

    st.header("Video Segmentation")

    uploaded = st.file_uploader(
        "Upload a road scene video",
        type=["mp4", "avi", "mov", "mkv", "webm", "m4v"],
        key="video_upload",
    )

    if uploaded is None:

        st.session_state.pop("video_result", None)
        st.session_state.pop("video_key", None)

        st.info("Upload a video to begin segmentation.")

        return

    try:

        validate_upload(uploaded)

    except ValueError as error:

        st.error(str(error))

        return

    key = upload_key(uploaded)

    if st.session_state.get("video_key") != key:

        st.session_state.pop("video_result", None)
        st.session_state["video_key"] = key

    st.caption(
        f"{uploaded.name} | "
        f"{uploaded.size / 1024**2:.2f} MB"
    )

    selected_mode = st.selectbox(
        "Output visualization",
        list(VIDEO_MODES),
    )

    mode = VIDEO_MODES[selected_mode]

    max_frames = st.number_input(
        "Maximum frames to process",
        min_value=1,
        max_value=MAX_VIDEO_FRAMES,
        value=MAX_VIDEO_FRAMES,
        step=1,
    )

    settings = (key, mode, max_frames)

    if st.session_state.get("video_settings") != settings:

        st.session_state.pop("video_result", None)
        st.session_state["video_settings"] = settings

    st.caption(
        "Video processing is performed offline on CPU. "
        "Audio is not preserved."
    )

    if st.button(
        "Run Video Segmentation",
        type="primary",
        use_container_width=True,
    ):

        st.session_state.pop("video_result", None)

        progress = st.progress(
            0,
            text="Preparing video...",
        )

        def update_progress(processed, total):

            if total:

                fraction = min(processed / total, 1.0)

                progress.progress(
                    fraction,
                    text=f"Processing {processed}/{total} frames",
                )

            else:

                progress.progress(
                    0,
                    text=f"Processed {processed} frames",
                )

        try:

            result = run_video_segmentation(
                uploaded=uploaded,
                predictor=predictor,
                lock=lock,
                mode=mode,
                max_frames=max_frames,
                progress_callback=update_progress,
            )

            st.session_state["video_result"] = result

            progress.progress(
                1.0,
                text="Video processing completed.",
            )

        except Exception as error:

            progress.empty()

            st.error(f"Video segmentation failed: {error}")

    result = st.session_state.get("video_result")

    if result is None:
        return

    report = result["report"]
    metadata = report["output_metadata"]

    if report["status"] == "COMPLETED":

        st.success("Video segmentation completed.")

    else:

        st.warning(
            "Video processing completed with a frame-count warning."
        )

    st.subheader("Segmentation Result")

    st.video(
        result["video"],
        format="video/mp4",
    )

    st.caption(
        "If the browser cannot play the MP4 codec, "
        "download the video and open it in a local player."
    )

    st.subheader("Video Information")

    columns = st.columns(4)

    columns[0].metric(
        "Resolution",
        f"{metadata['width']} × {metadata['height']}",
    )

    columns[1].metric(
        "Playback FPS",
        f"{metadata['fps']:.2f}",
    )

    columns[2].metric(
        "Processed Frames",
        report["processed_frames"],
    )

    columns[3].metric(
        "Duration",
        f"{metadata['duration_seconds']:.2f} s",
    )

    st.subheader("Processing Performance")

    columns = st.columns(3)

    columns[0].metric(
        "Processing Time",
        f"{report['processing_seconds']:.2f} s",
    )

    columns[1].metric(
        "Processing FPS",
        f"{report['processing_fps']:.2f}",
    )

    columns[2].metric(
        "Frame Latency",
        f"{report['mean_frame_latency_ms']:.2f} ms",
    )

    with st.expander("Detailed Timing Statistics"):

        timing = report["mean_prediction_timing"]

        for name, value in timing.items():

            st.write(f"{name}: {value:.2f} ms")

    st.subheader("Download Results")

    st.download_button(
        label="Download Segmented Video",
        data=result["video"],
        file_name=f"segmented_{mode}.mp4",
        mime="video/mp4",
        key="download_video",
        on_click="ignore",
        use_container_width=True,
    )

    render_report_download(
        report,
        "video_segmentation_report.json",
        "download_video_report",
    )