import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st

from app.utils import (
    load_predictor,
    render_class_legend,
)

from app.image_page import render_image_page
from app.video_page import render_video_page


def main():

    st.set_page_config(
        page_title="Road Scene Semantic Segmentation",
        page_icon="🚘",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Road Scene Semantic Segmentation")

    st.caption(
        "Deep learning-based road scene understanding "
        "using MobileNetV2 U-Net"
    )

    try:

        with st.spinner("Loading segmentation model..."):

            predictor, lock = load_predictor()

    except Exception as error:

        st.error(f"Model loading failed: {error}")

        st.stop()

    with st.sidebar:

        st.header("Configuration")

        task = st.radio(
            "Segmentation Type",
            ["Image", "Video"],
        )

        st.divider()

        st.subheader("Model Information")

        st.write("**Architecture:** MobileNetV2 U-Net")

        st.write(
            f"**Device:** {predictor.device}"
        )

        st.write(
            f"**Checkpoint Epoch:** "
            f"{predictor.checkpoint_epoch}"
        )

        width, height = predictor.image_size

        st.write(
            f"**Model Input:** {width} × {height}"
        )

        st.write(
            f"**Classes:** {len(predictor.classes)}"
        )

        st.success("Model loaded successfully")

        st.divider()

        st.subheader("Segmentation Classes")

        render_class_legend(predictor.classes)

        st.divider()

        st.caption(
            "Independent AI/ML Portfolio Project"
        )

    if task == "Image":

        render_image_page(predictor, lock)

    else:

        render_video_page(predictor, lock)

    st.divider()

    st.caption(
        "Research and portfolio demonstration only. "
        "Not intended for safety-critical driving systems."
    )


if __name__ == "__main__":
    main()