"""VGGT-Omega worker with metric scale from the calibrated camera baselines."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_LEFT = np.array([0, 0, 1])
_RIGHT = np.array([1, 2, 2])
_RESOLUTION = 512
_PATCH_SIZE = 16
_MAX_BASELINE_RELATIVE_ERROR = 0.35


def _crop_and_resize(image_shape: tuple[int, int]) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Return original-grid crop LTRB and processed (H,W) for the upstream max_size mode."""
    height, width = image_shape
    crop_width = min(width, 2 * height)
    crop_height = min(height, 2 * width)
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    patch_scale = (_RESOLUTION // _PATCH_SIZE) / max(crop_width, crop_height)
    dimensions = tuple(round(length * patch_scale) * _PATCH_SIZE for length in (crop_height, crop_width))
    return (left, top, left + crop_width, top + crop_height), dimensions


def _baseline_scale(extrinsics: np.ndarray, T_world_cam: np.ndarray) -> tuple[float, float]:
    """Return metres per model unit and relative baseline error for corresponding views.

    Predicted OpenCV world-to-camera R,t gives camera centre C=-R.T @ t in model units.
    Calibrated camera-to-world translations are centres in metres. Baseline lengths are
    invariant to a common rotation/translation, so s=median(||C_i-C_j||_m/||C_i-C_j||_model).
    """
    if extrinsics.shape != (3, 3, 4) or not np.isfinite(extrinsics).all():
        raise ValueError("VGGT-Omega did not predict three finite camera poses")
    predicted = -(extrinsics[:, :3, :3].transpose(0, 2, 1) @ extrinsics[:, :3, 3:4])[:, :, 0]
    calibrated = T_world_cam[:, :3, 3]
    estimated = np.linalg.norm(predicted[_LEFT] - predicted[_RIGHT], axis=1)
    measured = np.linalg.norm(calibrated[_LEFT] - calibrated[_RIGHT], axis=1)
    if np.any(estimated <= 1e-6) or np.any(measured <= 1e-6):
        raise ValueError("VGGT-Omega metric alignment requires distinct predicted and calibrated camera centres")
    scale = float(np.median(measured / estimated))
    error = float(np.max(np.abs(scale * estimated / measured - 1)))
    if error > _MAX_BASELINE_RELATIVE_ERROR:
        raise ValueError(f"VGGT-Omega metric alignment has inconsistent camera baselines (relative error {error:.3f})")
    return scale, error


def _restore(
    prediction: np.ndarray, image_shape: tuple[int, int], crop: tuple[int, int, int, int],
) -> np.ndarray:
    """Return original-grid float32 values, using nearest pixels at matched pixel centres.

    For original pixel u and crop origin l, u_processed = (u-l+0.5)*W_processed/W_crop - 0.5.
    Pixels outside the calibrated input crop have zero depth and confidence.
    """
    left, top, right, bottom = crop
    rows = ((np.arange(bottom - top) + 0.5) * prediction.shape[1] / (bottom - top)).astype(np.intp)
    cols = ((np.arange(right - left) + 0.5) * prediction.shape[2] / (right - left)).astype(np.intp)
    output = np.zeros((3, *image_shape), dtype=np.float32)
    output[:, top:bottom, left:right] = prediction[:, rows[:, None], cols]
    return output


class VGGTOmegaAdapter:
    """Run the local full VGGT-Omega 1B checkpoint on a calibrated triplet."""

    def __init__(self, *, source_dir: str | None, checkpoint: str) -> None:
        source = Path(source_dir or "models/vggt-omega").resolve()
        weights = Path(checkpoint).resolve()
        if not (source / "vggt_omega/models/vggt_omega.py").is_file():
            raise FileNotFoundError(f"VGGT-Omega source_dir not found: {source}")
        sys.path.insert(0, str(source))
        import torch
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.pose_enc import encoding_to_camera

        if not torch.cuda.is_available():
            raise RuntimeError("VGGT-Omega requires CUDA")
        model = VGGTOmega()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model = model.eval().to("cuda")
        self.torch = torch
        self.encoding_to_camera = encoding_to_camera
        self._info: dict[str, Any] = {
            "model": "VGGT-Omega 1B-512", "source_dir": str(source), "checkpoint": str(weights),
            "python_version": sys.version.split()[0], "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "device": "cuda:0", "device_name": torch.cuda.get_device_name(0),
            "depth_unit": "m", "metric_scale_source": "calibrated_camera_baselines", "calls": 0,
        }

    def infer(self, images: np.ndarray, intrinsics: np.ndarray, T_world_cam: np.ndarray) -> dict[str, Any]:
        """Return original-grid metric optical-axis depth, Z_m = s * Z_model.

        Images are three uint8 RGB views. VGGT-Omega estimates its own poses and intrinsics.
        The scale uses calibrated camera-to-world centres in metres. The caller later lifts
        the metric depth via p_world = T_world_cam @ [Z_m * K^-1 @ [u,v,1],1].
        """
        if images.dtype != np.uint8 or images.ndim != 4 or images.shape[0] != 3 or images.shape[-1] != 3:
            raise ValueError("VGGT-Omega images must be uint8 (3,H,W,3)")
        if min(images.shape[1:3]) <= 0 or intrinsics.shape != (3, 3, 3) or T_world_cam.shape != (3, 4, 4):
            raise ValueError("VGGT-Omega requires nonempty RGB images and three camera calibrations")
        image_shape = images.shape[1:3]
        crop, processed_shape = _crop_and_resize(image_shape)
        resized = np.stack([
            np.asarray(Image.fromarray(frame).crop(crop).resize(processed_shape[::-1], Image.Resampling.BICUBIC))
            for frame in images
        ])

        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            rgb = torch.from_numpy(resized).permute(0, 3, 1, 2).contiguous().to("cuda", dtype=torch.float32).div_(255)
            prediction = self.model(rgb)
            extrinsics, _ = self.encoding_to_camera(prediction["pose_enc"], processed_shape, build_intrinsics=False)
            extrinsics = extrinsics.squeeze(0).double().cpu().numpy()
            depth = prediction["depth"].squeeze(0).float().cpu().numpy()
            confidence = prediction["depth_conf"].squeeze(0).float().cpu().numpy()
        if depth.shape == (3, *processed_shape, 1):
            depth = depth[..., 0]
        if depth.shape != (3, *processed_shape) or confidence.shape != depth.shape:
            raise RuntimeError(f"VGGT-Omega returned incompatible depth/confidence shapes: {depth.shape}, {confidence.shape}")
        self._info.update({
            "calls": self._info["calls"] + 1, "inference_ms": (time.perf_counter() - started) * 1000,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "processed_shape": list(processed_shape), "output_shape": list(image_shape), "input_crop_xyxy": list(crop),
            "metric_alignment_error": None, "metric_scale": None, "max_relative_baseline_error": None,
        })
        try:
            scale, error = _baseline_scale(extrinsics, T_world_cam)
        except ValueError as exc:
            # An image set can fail pose reconstruction while the model remains usable.
            self._info.update(metric_alignment_error=str(exc), valid_fraction=0.0)
            return {"depth": np.zeros((3, *image_shape), dtype=np.float32), "depth_unit": "m"}

        output = _restore(depth * scale, image_shape, crop)
        output[~np.isfinite(output) | (output <= 0)] = 0
        conf = _restore(confidence, image_shape, crop)
        conf[~np.isfinite(conf) | (conf < 0) | (output == 0)] = 0
        self._info.update(metric_scale=scale, max_relative_baseline_error=error, valid_fraction=float((output > 0).mean()))
        return {"depth": output, "confidence": conf, "depth_unit": "m"}

    def describe(self) -> dict[str, Any]:
        return dict(self._info)

    def close(self) -> None:
        self.model = None
