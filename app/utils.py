import io
import json
import hashlib
import threading

import streamlit as st

from PIL import Image, ImageOps
import numpy as np

from src.inference import SegmentationPredictor


MAX_UPLOAD_MB = 50
MAX_IMAGE_PIXELS = 12_000_000
MAX_VIDEO_FRAMES = 1500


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


def decode_image(uploaded_file):

    validate_upload(uploaded_file)

    with Image.open(uploaded_file) as image:

        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(
                "Image exceeds the 12-megapixel limit."
            )

        image = ImageOps.exif_transpose(image)

        return np.array(image.convert("RGB"))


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
        use_container_width=True,
    )


def render_report_download(
    report,
    filename,
    key,
):

    st.download_button(
        label="Download Performance Report",
        data=report_to_bytes(report),
        file_name=filename,
        mime="application/json",
        key=key,
        on_click="ignore",
        use_container_width=True,
    )