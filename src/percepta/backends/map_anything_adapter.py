"""MapAnything Apache adapter for the calibrated three-view worker."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


class MapAnythingAdapter:
    """Return metric OpenCV camera +Z on each original pixel grid."""

    def __init__(
        self, *, source_dir: str, checkpoint: str, model_config: str,
        encoder_source_dir: str, process_res: int = 518,
    ) -> None:
        source, encoder = Path(source_dir).resolve(), Path(encoder_source_dir).resolve()
        if not (source / "mapanything/models/mapanything/model.py").is_file():
            raise FileNotFoundError(f"MapAnything source_dir not found: {source}")
        if not (encoder / "hubconf.py").is_file():
            raise FileNotFoundError(f"DINOv2 encoder_source_dir not found: {encoder}")
        if type(process_res) is not int or process_res < 28 or process_res % 14:
            raise ValueError("MapAnything process_res must be a multiple of 14 and at least 28")
        sys.path.insert(0, str(source))
        import cv2
        import torch
        from mapanything.models import MapAnything
        from safetensors.torch import load_model
        from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

        if not torch.cuda.is_available():
            raise RuntimeError("MapAnything requires CUDA")
        config = json.loads(Path(model_config).read_text())
        config["encoder_config"]["torch_hub_pretrained"] = False
        load_hub = torch.hub.load

        def load_local_encoder(repository, name, **kwargs):
            if repository != "facebookresearch/dinov2":
                raise ValueError(f"Unexpected MapAnything encoder repository: {repository}")
            return load_hub(str(encoder), name, source="local", pretrained=False)

        with patch.object(torch.hub, "load", load_local_encoder):
            model = MapAnything(**config)
        load_model(model, checkpoint, strict=True, device="cpu")
        self.model = model.to("cuda").eval()
        self.torch, self.cv2 = torch, cv2
        self.process_res = process_res
        norm = IMAGE_NORMALIZATION_DICT[model.encoder.data_norm_type]
        self.mean = torch.as_tensor(norm.mean, dtype=torch.float32, device="cuda")[None, :, None, None]
        self.std = torch.as_tensor(norm.std, dtype=torch.float32, device="cuda")[None, :, None, None]
        self._info = {
            "model": "MapAnything Apache",
            "device": "cuda:0",
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "process_res": process_res,
            "metric_scale_source": "model_conditioned_on_calibrated_camera_baseline",
        }

    def infer(self, images: np.ndarray, intrinsics: np.ndarray, T_world_cam: np.ndarray) -> dict:
        """Return (3,H,W) metric camera Z with zero marking invalid pixels.

        Rebase poses as `T_local_cam = inv(T_world_cam[0]) @ T_world_cam`.
        Resize without cropping and update the principal point using the matching
        pixel-center rule `u_scaled = (u + 0.5) * W_scaled / W - 0.5` (likewise v).
        """
        torch, cv2 = self.torch, self.cv2
        height, width = images.shape[1:3]
        scale = self.process_res / max(height, width)
        out_h, out_w = (max(14, round(size * scale / 14) * 14) for size in (height, width))
        sx, sy = out_w / width, out_h / height
        resize_transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        cameras = (resize_transform @ intrinsics).astype(np.float32)
        poses = np.linalg.solve(T_world_cam[0], T_world_cam).astype(np.float32)
        poses[0] = np.eye(4, dtype=np.float32)
        views = []
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            for image, camera, pose in zip(images, cameras, poses, strict=True):
                resized = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                rgb = torch.as_tensor(resized, device="cuda").permute(2, 0, 1)[None].float() / 255
                views.append({
                    "img": (rgb - self.mean) / self.std,
                    "data_norm_type": [self.model.encoder.data_norm_type],
                    "intrinsics": torch.from_numpy(camera)[None],
                    "camera_poses": torch.from_numpy(pose)[None],
                    "is_metric_scale": torch.ones(1, dtype=torch.bool),
                })
            output = self.model.infer(views, memory_efficient_inference=True, minibatch_size=1)

        if len(output) != 3:
            raise RuntimeError(f"MapAnything returned {len(output)} views, expected 3")
        depth_maps, confidence_maps = [], []
        for view in output:
            raw = view["depth_z"].float().cpu().numpy()
            if raw.shape != (1, out_h, out_w, 1):
                raise RuntimeError(f"Unexpected MapAnything depth shape: {raw.shape}")
            depth = cv2.resize(raw[0, :, :, 0], (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
            invalid = ~np.isfinite(depth) | (depth <= 0)
            depth[invalid] = 0
            depth_maps.append(depth)
            if "conf" in view:
                raw_conf = view["conf"].float().cpu().numpy()
                if raw_conf.shape != (1, out_h, out_w):
                    raise RuntimeError(f"Unexpected MapAnything confidence shape: {raw_conf.shape}")
                confidence = cv2.resize(raw_conf[0], (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
                confidence[invalid | ~np.isfinite(confidence) | (confidence < 0)] = 0
                confidence_maps.append(confidence)

        self._info["inference_ms"] = (time.perf_counter() - started) * 1000
        self._info["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated())
        self._info["processed_shape"] = [out_h, out_w]
        confidence = np.stack(confidence_maps) if len(confidence_maps) == 3 else None
        return {"depth": np.stack(depth_maps), "confidence": confidence, "depth_unit": "m"}

    def describe(self) -> dict:
        return dict(self._info)

    def close(self) -> None:
        self.model = None
        self.torch.cuda.empty_cache()
