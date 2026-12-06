import time
import math

from pathlib import Path

import cv2
import numpy as np
import yaml

from src.dataset_utils import PROJECT_ROOT, save_json
from src.inference import SegmentationPredictor


def load_video_config():

    path = PROJECT_ROOT / "configs/video.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


class VideoSegmenter:

    def __init__(self, predictor=None):

        self.config = load_video_config()

        self.predictor = (
            predictor
            if predictor is not None
            else SegmentationPredictor()
        )

    def get_metadata(self, capture):

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if width <= 0 or height <= 0:
            raise ValueError("Invalid video resolution.")

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS.")

        frame_count = max(frame_count, 0)

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": (
                frame_count / fps
                if frame_count > 0
                else None
            ),
        }

    def process_frame(self, frame, mode="overlay"):

        if mode not in self.config["supported_modes"]:
            raise ValueError(f"Unsupported mode: {mode}")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = self.predictor.predict(rgb)

        if mode == "overlay":

            output = result["overlay"]

        elif mode == "mask":

            output = result["color_mask"]

        else:

            output = np.concatenate(
                (rgb, result["overlay"]),
                axis=1,
            )

        output = cv2.cvtColor(
            output,
            cv2.COLOR_RGB2BGR,
        )

        return output, result["timing"]

    def process_video(
        self,
        input_path,
        output_path,
        mode=None,
        max_frames=None,
        progress_callback=None,
    ):

        input_path = Path(input_path)
        output_path = Path(output_path)

        mode = mode or self.config["default_mode"]

        if mode not in self.config["supported_modes"]:
            raise ValueError(f"Unsupported mode: {mode}")

        if not input_path.is_file():
            raise FileNotFoundError(input_path)

        if input_path.suffix.lower() not in self.config[
            "supported_extensions"
        ]:
            raise ValueError("Unsupported video format.")

        if output_path.suffix.lower() != self.config[
            "output_extension"
        ]:
            raise ValueError("Output must be an MP4 file.")

        if input_path.resolve() == output_path.resolve():
            raise ValueError(
                "Input and output paths must be different."
            )

        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive.")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = output_path.with_name(
            f"{output_path.stem}.partial.mp4"
        )

        if temporary_path.exists():
            raise FileExistsError(temporary_path)

        capture = cv2.VideoCapture(str(input_path))
        writer = None

        processed = 0
        completed = False

        timings = {
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "postprocess_ms": 0.0,
            "total_ms": 0.0,
        }

        try:

            if not capture.isOpened():
                raise ValueError("Unable to open input video.")

            metadata = self.get_metadata(capture)

            width = metadata["width"]
            height = metadata["height"]
            fps = metadata["fps"]

            output_width = (
                width * 2
                if mode == "side_by_side"
                else width
            )

            output_height = height

            if output_width % 2 or output_height % 2:
                raise ValueError(
                    "MP4 output requires even frame dimensions."
                )

            total_frames = metadata["frame_count"] or None

            if max_frames is not None:

                total_frames = (
                    min(total_frames, max_frames)
                    if total_frames is not None
                    else max_frames
                )

            fourcc = cv2.VideoWriter_fourcc(
                *self.config["codec"]
            )

            writer = cv2.VideoWriter(
                str(temporary_path),
                fourcc,
                fps,
                (output_width, output_height),
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "Unable to initialize video writer."
                )

            start = time.perf_counter()

            while True:

                if (
                    max_frames is not None
                    and processed >= max_frames
                ):
                    break

                success, frame = capture.read()

                if not success:
                    break

                if frame.shape[:2] != (height, width):
                    raise ValueError(
                        "Unexpected frame dimensions."
                    )

                output, timing = self.process_frame(
                    frame,
                    mode,
                )

                writer.write(output)

                processed += 1

                for key in timings:
                    timings[key] += timing[key]

                if progress_callback is not None:

                    progress_callback(
                        processed,
                        total_frames,
                    )

            if processed == 0:
                raise RuntimeError("No frames were processed.")

            writer.release()
            writer = None

            elapsed = time.perf_counter() - start

            completed = True

        finally:

            capture.release()

            if writer is not None:
                writer.release()

            if not completed and temporary_path.exists():
                temporary_path.unlink()

        temporary_path.replace(output_path)

        expected_frames = metadata["frame_count"]

        if expected_frames > 0 and max_frames is not None:
            expected_frames = min(expected_frames, max_frames)

        status = (
            "COMPLETED_WITH_WARNING"
            if expected_frames > 0
            and processed < expected_frames
            else "COMPLETED"
        )

        report = {
            "input_video": str(input_path),
            "output_video": str(output_path),
            "device": str(self.predictor.device),
            "checkpoint_epoch": self.predictor.checkpoint_epoch,
            "mode": mode,
            "codec": self.config["codec"],
            "input_metadata": metadata,
            "output_metadata": {
                "width": output_width,
                "height": output_height,
                "fps": fps,
                "frame_count": processed,
                "duration_seconds": round(
                    processed / fps, 4
                ),
            },
            "max_frames": max_frames,
            "processed_frames": processed,
            "processing_seconds": round(elapsed, 4),
            "processing_fps": round(
                processed / elapsed, 4
            ),
            "mean_frame_latency_ms": round(
                elapsed / processed * 1000, 4
            ),
            "mean_prediction_timing": {
                key: round(value / processed, 4)
                for key, value in timings.items()
            },
            "audio_preserved": False,
            "status": status,
        }

        report_path = output_path.with_name(
            f"{output_path.stem}_report.json"
        )

        save_json(report, report_path)

        return report