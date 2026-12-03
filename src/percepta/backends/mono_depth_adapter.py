"""Local upstream adapters for one RGB frame and aligned metric camera +Z depth."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .base import BackendRequestError
from .da3_adapter import validate_image_shape


class MonoDepthAdapter:
    """Load one checkpoint in the worker's isolated Python environment."""

    def __init__(
        self, *, model: str, checkpoint: str, source_dir: str | None = None,
        model_config: str | None = None, device: str = "cuda",
        support_source_dirs: list[str] | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"{model} was configured for CUDA, which is unavailable")
        path = Path(checkpoint).resolve(strict=True)
        for directory in support_source_dirs or ():
            support = Path(directory).resolve(strict=True)
            if not support.is_dir():
                raise ValueError(f"{model} support source must be a directory: {support}")
            sys.path.insert(0, str(support))
        if model != "yolo26-depth":
            if source_dir is None:
                raise ValueError(f"{model} requires a local upstream checkout")
            source = Path(source_dir).resolve(strict=True)
            if not source.is_dir():
                raise ValueError(f"{model} source_dir must be a directory")
            if model in {"da3metric", "depth-pro-2"}:
                source = source / "src"
            elif model == "depth-anything-v2-metric":
                source = source / "metric_depth"
            sys.path.insert(0, str(source.resolve(strict=True)))
        self.model = self._load(model, path, model_config)
        self._model_name = model
        self._info = {"model": model, "device": str(self.device), "calls": 0}

    def _load(self, model: str, checkpoint: Path, model_config: str | None):
        if model == "yolo26-depth":
            from ultralytics import YOLO

            return YOLO(str(checkpoint), task="depth")
        if model == "da3metric":
            from depth_anything_3.api import DepthAnything3
            from safetensors.torch import load_model

            config_path = Path(model_config) if model_config else checkpoint.with_name("config.json")
            if json.loads(config_path.read_text()).get("model_name") != "da3metric-large":
                raise ValueError("DA3Metric requires the official DA3Metric-Large model config")
            predictor = DepthAnything3(model_name="da3metric-large")
            load_model(predictor, str(checkpoint), strict=True, device="cpu")
        elif model == "depth-anything-v2-metric":
            from depth_anything_v2.dpt import DepthAnythingV2

            predictor = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20)
            predictor.load_state_dict(self.torch.load(checkpoint, map_location="cpu", weights_only=True))
        elif model == "moge3":
            from moge.model.v3 import MoGeModel

            predictor = MoGeModel.from_pretrained(checkpoint)
        elif model == "optigeo":
            from optigeo.model import import_model_class_by_version

            predictor = import_model_class_by_version().from_pretrained(str(checkpoint))
        elif model == "depth-pro-2":
            from depth_pro_2 import PRESETS, create_model_and_transforms

            config = replace(PRESETS["depthpro2-s"], checkpoint_uri=str(checkpoint), fov_checkpoint_uri=None)
            predictor, self._transform = create_model_and_transforms(config, device=self.device)
        else:
            raise ValueError(f"unknown mono depth model: {model}")
        return predictor.to(self.device).eval()

    def infer(self, image: np.ndarray, intrinsics: np.ndarray | None) -> np.ndarray:
        """Return finite original-grid float32 metres along the camera's +Z axis.

        When provided, the pixel intrinsics map points by ``uv_h = K @ p_cam``.
        Zero is reserved for invalid depth samples.
        """
        started = time.perf_counter()
        with self.torch.inference_mode():
            prediction = self._predict(image, intrinsics)
        depth = np.asarray(prediction, dtype=np.float32).copy()
        if depth.shape != image.shape[:2]:
            raise RuntimeError(f"model returned an unexpected mono depth shape: {depth.shape}")
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        self._info.update(calls=self._info["calls"] + 1, inference_ms=(time.perf_counter() - started) * 1000)
        return depth

    def _predict(self, image: np.ndarray, K: np.ndarray | None) -> np.ndarray:
        name = self._model_name
        if name == "yolo26-depth":
            bgr = np.ascontiguousarray(image[:, :, ::-1])
            prediction = self.model.predict(bgr, device=str(self.device), verbose=False)[0]
            return prediction.depth.data.detach().float().cpu().numpy()
        if name == "da3metric":
            return self._predict_da3(image, K)
        if name == "depth-anything-v2-metric":
            bgr = np.ascontiguousarray(image[:, :, ::-1])
            tensor, shape = self.model.image2tensor(bgr)
            depth = self.model(tensor.to(self.device))
            return self.torch.nn.functional.interpolate(
                depth[:, None], shape, mode="bilinear", align_corners=True,
            )[0, 0].cpu().numpy()
        if name == "depth-pro-2":
            if K is None:
                raise BackendRequestError("Depth Pro 2 requires calibrated horizontal focal length")
            prediction = self.model.infer(self._transform(image), f_px=float(K[0, 0]))
            return prediction["depth"].float().cpu().numpy()
        focal_fov = None if K is None else math.degrees(2 * math.atan2(image.shape[1], 2 * K[0, 0]))
        tensor = self.torch.from_numpy(image).to(self.device).permute(2, 0, 1).float() / 255
        prediction = self.model.infer(tensor, fov_x=focal_fov)
        return prediction["depth"].float().cpu().numpy()

    def _predict_da3(self, image: np.ndarray, K: np.ndarray | None) -> np.ndarray:
        if K is None:
            raise BackendRequestError("DA3Metric requires calibrated pixel focal lengths")
        try:
            validate_image_shape(image.shape[:2])
        except ValueError as exc:
            raise BackendRequestError(str(exc)) from exc
        prediction = self.model.inference([image], process_res=504, process_res_method="upper_bound_resize")
        depth = np.asarray(prediction.depth[0], dtype=np.float32)
        focal = (K[0, 0] + K[1, 1]) / 2
        rows = np.arange(image.shape[0]) * depth.shape[0] // image.shape[0]
        cols = np.arange(image.shape[1]) * depth.shape[1] // image.shape[1]
        return depth[rows[:, None], cols] * (focal / 300)

    def describe(self) -> dict:
        return dict(self._info)

    def close(self) -> None:
        self.model = None
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
