import time

import cv2
import numpy as np
import torch
import yaml

from PIL import Image, ImageOps

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_palette,
    save_json,
)

from src.model import build_model
from src.transforms import load_training_config


def load_inference_config():

    path = PROJECT_ROOT / "configs/inference.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


class SegmentationPredictor:

    def __init__(self, checkpoint=None):

        self.config = load_inference_config()
        self.dataset_config = load_config()

        training_config = load_training_config()

        self.device = torch.device(
            self.config["device"]
        )

        torch.set_num_threads(
            self.config["cpu_threads"]
        )

        self.image_size = tuple(
            self.dataset_config["image_size"]
        )

        self.classes = self.dataset_config["classes"]

        self.palette = get_palette(
            self.dataset_config
        )

        self.palette_bgr = np.ascontiguousarray(
            self.palette[:, ::-1]
        )

        self.alpha = self.config["overlay_alpha"]

        self.mean = np.array(
            training_config["normalization"]["mean"],
            dtype=np.float32,
        )

        self.std = np.array(
            training_config["normalization"]["std"],
            dtype=np.float32,
        )

        self.checkpoint = PROJECT_ROOT / (
            checkpoint or self.config["checkpoint"]
        )

        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)

        self.model = build_model(pretrained=False)

        checkpoint_data = torch.load(
            self.checkpoint,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(
            checkpoint_data["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.checkpoint_epoch = checkpoint_data["epoch"]

    def load_image(self, image_path):

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)

            return np.array(image.convert("RGB"))

    def validate_image(self, image):

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):

            raise ValueError(
                "Expected a non-empty uint8 color image."
            )

    def preprocess(self, image):

        resized = cv2.resize(
            image,
            self.image_size,
            interpolation=cv2.INTER_LINEAR,
        )

        normalized = resized.astype(np.float32) / 255.0

        normalized = (
            normalized - self.mean
        ) / self.std

        tensor = torch.from_numpy(normalized)

        tensor = tensor.permute(2, 0, 1)

        tensor = tensor.unsqueeze(0).contiguous()

        return tensor.to(self.device)

    @torch.inference_mode()
    def predict_mask(self, tensor):

        logits = self.model(tensor)

        mask = logits.argmax(dim=1)

        return (
            mask.squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

    def calculate_distribution(self, mask):

        counts = np.bincount(
            mask.ravel(),
            minlength=len(self.classes),
        )

        return {
            self.classes[i]["name"]: {
                "pixels": int(count),
                "percentage": round(
                    count / mask.size * 100,
                    4,
                ),
            }

            for i, count in enumerate(counts)
        }

    def create_color_mask(
        self,
        mask,
        width,
        height,
        palette=None,
    ):

        if palette is None:
            palette = self.palette

        color_mask = palette[mask]

        return cv2.resize(
            color_mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    def create_overlay(self, image, color_mask):

        return cv2.addWeighted(
            image,
            1.0 - self.alpha,
            color_mask,
            self.alpha,
            0,
        )

    @torch.inference_mode()
    def predict(
        self,
        image,
        include_statistics=True,
        include_overlay=True,
    ):

        self.validate_image(image)

        start = time.perf_counter()

        height, width = image.shape[:2]

        tensor = self.preprocess(image)

        preprocess_end = time.perf_counter()

        small_mask = self.predict_mask(tensor)

        inference_end = time.perf_counter()

        mask = cv2.resize(
            small_mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        color_mask = self.create_color_mask(
            small_mask,
            width,
            height,
        )

        result = {
            "mask": mask,
            "color_mask": color_mask,
        }

        if include_overlay:

            result["overlay"] = self.create_overlay(
                image,
                color_mask,
            )

        if include_statistics:

            result["class_distribution"] = (
                self.calculate_distribution(mask)
            )

        end = time.perf_counter()

        result["timing"] = {
            "preprocess_ms": round(
                (preprocess_end - start) * 1000, 4
            ),
            "inference_ms": round(
                (inference_end - preprocess_end) * 1000, 4
            ),
            "postprocess_ms": round(
                (end - inference_end) * 1000, 4
            ),
            "total_ms": round(
                (end - start) * 1000, 4
            ),
        }

        return result

    @torch.inference_mode()
    def predict_video_frame(
        self,
        frame,
        mode="overlay",
    ):

        self.validate_image(frame)

        if mode not in (
            "overlay",
            "mask",
            "side_by_side",
        ):

            raise ValueError(
                f"Unsupported mode: {mode}"
            )

        start = time.perf_counter()

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        tensor = self.preprocess(rgb)

        preprocess_end = time.perf_counter()

        small_mask = self.predict_mask(tensor)

        inference_end = time.perf_counter()

        color_mask = self.create_color_mask(
            small_mask,
            width,
            height,
            palette=self.palette_bgr,
        )

        if mode == "mask":

            output = color_mask

        else:

            overlay = self.create_overlay(
                frame,
                color_mask,
            )

            if mode == "overlay":

                output = overlay

            else:

                output = np.concatenate(
                    (frame, overlay),
                    axis=1,
                )

        end = time.perf_counter()

        timing = {
            "preprocess_ms": round(
                (preprocess_end - start) * 1000, 4
            ),
            "inference_ms": round(
                (inference_end - preprocess_end) * 1000, 4
            ),
            "postprocess_ms": round(
                (end - inference_end) * 1000, 4
            ),
            "total_ms": round(
                (end - start) * 1000, 4
            ),
        }

        return output, timing

    def predict_file(self, image_path):

        image = self.load_image(image_path)

        result = self.predict(image)

        result["original"] = image

        return result


def save_prediction(result, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name in (
        "original",
        "mask",
        "color_mask",
        "overlay",
    ):

        if name in result:

            Image.fromarray(result[name]).save(
                output_dir / f"{name}.png"
            )

    height, width = result["mask"].shape

    report = {
        "width": width,
        "height": height,
        "class_distribution": result["class_distribution"],
        "timing": result["timing"],
        "status": "COMPLETED",
    }

    save_json(
        report,
        output_dir / "prediction_report.json",
    )

    return report