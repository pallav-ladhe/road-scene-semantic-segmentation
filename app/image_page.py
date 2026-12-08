import pandas as pd
import streamlit as st

from app.utils import (
    clear_state,
    get_decoded_image,
    render_image_download,
    render_report_download,
)


def render_image_page(predictor, lock):

    st.header("Image Segmentation")

    uploaded = st.file_uploader(
        "Upload a road scene image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="image_upload",
    )

    if uploaded is None:

        clear_state(
            st.session_state,
            "image_key",
            "decoded_image",
            "image_result",
        )

        st.info(
            "Upload an image to begin segmentation."
        )

        return

    try:

        image = get_decoded_image(
            uploaded,
            st.session_state,
        )

    except Exception as error:

        clear_state(
            st.session_state,
            "image_key",
            "decoded_image",
            "image_result",
        )

        st.error(f"Unable to load image: {error}")

        return

    height, width = image.shape[:2]

    st.caption(
        f"{uploaded.name} | {width} × {height} pixels"
    )

    if st.button(
        "Run Image Segmentation",
        type="primary",
        width="stretch",
    ):

        clear_state(
            st.session_state,
            "image_result",
        )

        try:

            with st.spinner("Segmenting image..."):

                with lock:

                    result = predictor.predict(image)

                st.session_state["image_result"] = result

        except Exception as error:

            st.error(f"Segmentation failed: {error}")

    result = st.session_state.get("image_result")

    if result is None:

        st.image(
            image,
            caption="Original Image",
            width="stretch",
        )

        return

    st.subheader("Segmentation Results")

    columns = st.columns(3)

    with columns[0]:

        st.image(
            image,
            caption="Original Image",
            width="stretch",
        )

    with columns[1]:

        st.image(
            result["color_mask"],
            caption="Segmentation Mask",
            width="stretch",
        )

    with columns[2]:

        st.image(
            result["overlay"],
            caption="Segmentation Overlay",
            width="stretch",
        )

    timing = result["timing"]

    st.subheader("Inference Performance")

    metrics = st.columns(4)

    metrics[0].metric(
        "Preprocessing",
        f"{timing['preprocess_ms']:.2f} ms",
    )

    metrics[1].metric(
        "Model Inference",
        f"{timing['inference_ms']:.2f} ms",
    )

    metrics[2].metric(
        "Postprocessing",
        f"{timing['postprocess_ms']:.2f} ms",
    )

    metrics[3].metric(
        "Total Latency",
        f"{timing['total_ms']:.2f} ms",
    )

    st.subheader("Predicted Class Distribution")

    rows = [
        {
            "Class": name,
            "Pixels": values["pixels"],
            "Percentage": values["percentage"],
        }

        for name, values
        in result["class_distribution"].items()
    ]

    dataframe = pd.DataFrame(rows)

    left, right = st.columns(2)

    with left:

        st.dataframe(
            dataframe,
            hide_index=True,
            width="stretch",
        )

    with right:

        st.bar_chart(
            dataframe.set_index("Class")["Percentage"]
        )

    st.caption(
        "Class percentages represent predicted pixel "
        "coverage, not model confidence or accuracy."
    )

    st.subheader("Download Results")

    downloads = st.columns(3)

    with downloads[0]:

        render_image_download(
            "Download Color Mask",
            result["color_mask"],
            "segmentation_mask.png",
            "download_color_mask",
        )

    with downloads[1]:

        render_image_download(
            "Download Overlay",
            result["overlay"],
            "segmentation_overlay.png",
            "download_overlay",
        )

    with downloads[2]:

        render_image_download(
            "Download Class-ID Mask",
            result["mask"],
            "class_id_mask.png",
            "download_id_mask",
        )

    report = {
        "filename": uploaded.name,
        "width": width,
        "height": height,
        "device": str(predictor.device),
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "class_distribution": result["class_distribution"],
        "timing": timing,
        "status": "COMPLETED",
    }

    render_report_download(
        report,
        "image_segmentation_report.json",
        "download_image_report",
    )