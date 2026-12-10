
# Streamlit Application

[Back to README](../README.md)

## Overview

The Streamlit application provides an interactive interface for image and video semantic segmentation using the trained MobileNetV2 U-Net model.

## Launch Application

Ensure that the trained checkpoint is available as described in [Model Setup](inference.md#model-setup).

Run from the project root:

```bash
python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

## Image Segmentation

1. Select Image from the sidebar.
2. Upload a supported image.
3. Click Run Image Segmentation.
4. Review the original image, segmentation mask, and overlay.
5. Inspect inference performance and class distribution.
6. Download the required outputs.

### Segmentation Results

![Image Segmentation Results](assets/screenshots/image_segmentation1.png)

The application displays the original image, predicted color mask, and segmentation overlay.

### Performance and Class Distribution

![Image Inference Performance](assets/screenshots/image_segmentation2.png)

The application provides preprocessing, inference, and postprocessing latency along with predicted class distributions.

The predicted class percentages represent pixel coverage rather than prediction confidence or model accuracy.

### Available Downloads

- Color segmentation mask.
- Segmentation overlay.
- Class-ID mask.
- JSON performance report.

## Video Segmentation

1. Select Video from the sidebar.
2. Upload a supported video.
3. Select the output visualization mode.
4. Configure the maximum frame count.
5. Click Run Video Segmentation.
6. Monitor the processing progress.
7. Review video metadata and performance statistics.
8. Download the segmented video and JSON report.

### Video Configuration

![Video Segmentation Configuration](assets/screenshots/video_segmentation1.png)

### Video Segmentation Demonstration

![Side-by-Side Video Segmentation Example](assets/samples/video_segmentation_example.png)

A representative frame extracted from the processed side-by-side video.

The original video frame is displayed on the left and the predicted segmentation overlay on the right.

### Processing Results

![Video Processing Performance and Downloads](assets/screenshots/video_segmentation3.png)

The application reports video resolution, playback FPS, processed frame count, processing duration, processing FPS, and frame latency.

Performance values displayed in the screenshots represent individual application runs rather than controlled benchmark averages.

See [Experiments](experiments.md) for detailed CPU inference benchmarks.

### Visualization Modes

| Mode | Description |
|---|---|
| Segmentation Overlay | Segmentation blended with the original video |
| Color Mask | Color-coded predicted semantic regions |
| Side-by-Side Comparison | Original video alongside the segmentation overlay |

### Download Files

| Mode | Video | Report |
|---|---|---|
| Overlay | segmented_overlay.mp4 | video_segmentation_report_overlay.json |
| Mask | segmented_mask.mp4 | video_segmentation_report_mask.json |
| Side-by-Side | segmented_side_by_side.mp4 | video_segmentation_report_side_by_side.json |

## Application Architecture

| Component | Responsibility |
|---|---|
| streamlit_app.py | Application entry point and navigation |
| image_page.py | Image segmentation workflow |
| video_page.py | Video segmentation workflow |
| utils.py | Model caching, upload handling and shared utilities |
| config.toml | Streamlit configuration |

## Application Optimization

- Shared cached model resource.
- Inference locking for shared model access.
- Session-based decoded image reuse.
- Stale-result invalidation when uploads or settings change.
- Throttled video progress updates.
- Temporary video file cleanup.
- Independent download widget keys for each mode.

## Application Limits

| Parameter | Limit |
|---|---|
| Maximum Upload Size | 50 MiB |
| Maximum Image Size | 12 megapixels |
| Maximum Video Pixel Count | 2,073,600 pixels per frame |
| Maximum Video Frames | 1,500 |
| Processing Device | CPU |

## Verification

```bash
python -m scripts.verify_app
python -m scripts.verify_app_optimization
```

The application also passed 19 manual verification checks covering segmentation, downloads, state management, invalid inputs, and stability.

## Known Limitations

- Video processing is offline rather than real-time.
- Video audio is not preserved.
- MP4 browser playback depends on codec support.
- Downloaded videos can be opened using a compatible local video player.
- Video uploads and generated output bytes consume session memory.
- Peak application memory consumption has not been benchmarked.

The application is intended for research, education, and portfolio demonstrations.

## Asset Attribution

### Image Source

Image demonstrations use the [comma10k dataset](https://github.com/commaai/comma10k), provided by comma.ai.

Dataset-derived images remain subject to the original dataset license.

### Video Source

Demonstration footage: [Cars Traveling on Expressway](https://www.pexels.com/video/cars-traveling-on-expressway-5382495/) by 8 K, provided through Pexels.

The footage was modified for semantic segmentation demonstration under the [Pexels License](https://www.pexels.com/license/).

The original footage is not included in this repository.

The Pexels-derived demonstration asset remains subject to the Pexels License and is not covered by the project's source code license.
