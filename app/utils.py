import io
import json
import time
import hashlib
import threading

import streamlit as st
import numpy as np

from PIL import Image, ImageOps

from src.inference import SegmentationPredictor


MAX_UPLOAD_MB = 50
MAX_IMAGE_PIXELS = 12_000_000
MAX_VIDEO_FRAMES = 1500
MAX_VIDEO_PIXELS = 1920 * 1080
PROGRESS_INTERVAL = 0.2


@st.cache_resource
def load_predictor():

    return SegmentationPredictor(), threading.Lock()


def upload_key(uploaded_file):

    return hashlib.sha256(
        uploaded_file.getbuffer()
    ).hexdigest()


def validate_upload(uploaded_file):

    if uploaded_file.size == 0:

        raise ValueError("Uploaded file is empty.")

    if uploaded_file.size > MAX_UPLOAD_MB * 1024**2:

        raise ValueError(
            f"Maximum upload size is {MAX_UPLOAD_MB} MB."
        )


def clear_state(state, *keys):

    for key in keys:

        state.pop(key, None)


def sync_state(state, key, value, *dependent_keys):

    if state.get(key) != value:

        clear_state(state, *dependent_keys)

        state[key] = value

        return True

    return False


def decode_image(uploaded_file):

    validate_upload(uploaded_file)

    uploaded_file.seek(0)

    with Image.open(uploaded_file) as image:

        if image.width * image.height > MAX_IMAGE_PIXELS:

            raise ValueError(
                "Image exceeds the 12-megapixel limit."
            )

        image = ImageOps.exif_transpose(image)

        return np.array(image.convert("RGB"))


def get_decoded_image(uploaded_file, state):

    validate_upload(uploaded_file)

    key = upload_key(uploaded_file)

    sync_state(
        state,
        "image_key",
        key,
        "decoded_image",
        "image_result",
    )

    if "decoded_image" not in state:

        state["decoded_image"] = decode_image(
            uploaded_file
        )

    return state["decoded_image"]


def image_to_bytes(image):

    buffer = io.BytesIO()

    Image.fromarray(image).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def report_to_bytes(report):

    return json.dumps(
        report,
        indent=4,
    ).encode("utf-8")


def create_progress_callback(
    update,
    interval=PROGRESS_INTERVAL,
    clock=time.monotonic,
):

    if interval < 0:

        raise ValueError(
            "Progress interval cannot be negative."
        )

    last_update = float("-inf")

    def callback(processed, total):

        nonlocal last_update

        now = clock()

        completed = (
            total is not None
            and total > 0
            and processed >= total
        )

        if completed or now - last_update >= interval:

            update(processed, total)

            last_update = now

    return callback


def render_class_legend(classes):

    for class_info in classes.values():

        name = class_info["name"]

        r, g, b = class_info["color"]

        st.markdown(
            f'<span style="display:inline-block;'
            f'width:13px;height:13px;'
            f'background:rgb({r},{g},{b});'
            f'border-radius:3px;'
            f'margin-right:8px;"></span>{name}',
            unsafe_allow_html=True,
        )


def render_image_download(
    label,
    image,
    filename,
    key,
):

    st.download_button(
        label=label,
        data=image_to_bytes(image),
        file_name=filename,
        mime="image/png",
        key=key,
        on_click="ignore",
        width="stretch",
    )


def render_report_download(report, filename, key):

    st.download_button(
        label="Download Performance Report",
        data=report_to_bytes(report),
        file_name=filename,
        mime="application/json",
        key=key,
        on_click="ignore",
        width="stretch",
    )