"""Lite Any Stereo V2 Small adapter for the resident stereo worker."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np


class LiteAnyStereoAdapter:
    """Estimate rectified left pixel disparity d = u_left - u_right."""

    def __init__(self, *, source_dir: str, checkpoint: str, max_disp: int = 192) -> None:
        if type(max_disp) is not int or max_disp < 32 or max_disp % 32:
            raise ValueError("LAS2 max_disp must be a positive multiple of 32")
        source = Path(source_dir).resolve()
        if not (source / "core/models.py").is_file():
            raise FileNotFoundError(f"Lite Any Stereo source_dir not found: {source}")
        sys.path.insert(0, str(source))
        import torch
        from core.models import build_model, load_model_weights
        from core.utils.utils import InputPadder

        if not torch.cuda.is_available():
            raise RuntimeError("Lite Any Stereo V2 requires CUDA")
        torch.backends.cudnn.deterministic = True
        model = build_model("las2", fnet_pretrained=False, model_size="s", max_disp=max_disp)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        load_model_weights(model, weights, strict=True)
        self.model = model.to("cuda").eval()
        self.torch = torch
        self.padder = InputPadder
        self.max_disp = max_disp
        self._info = {
            "model": "Lite Any Stereo V2 Small",
            "device": "cuda:0",
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "max_disp": max_disp,
        }

    def infer_pair(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Map rectified RGB to original-grid left disparity in pixels."""
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            images = [
                torch.as_tensor(image.copy(), device="cuda").float().permute(2, 0, 1)[None]
                for image in (left, right)
            ]
            padder = self.padder(images[0].shape, divis_by=32)
            first, second = padder.pad(*images)
            disparity = self.model(first, second, max_disp=self.max_disp, test_mode=True)
            disparity = padder.unpad(disparity.float()).cpu().numpy()
        self._info["inference_ms"] = (time.perf_counter() - started) * 1000
        self._info["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated())
        if disparity.shape != (1, 1, *left.shape[:2]):
            raise RuntimeError(f"Unexpected LAS2 disparity shape: {disparity.shape}")
        return np.ascontiguousarray(disparity[0, 0], dtype=np.float32)

    def describe(self) -> dict:
        return dict(self._info)

    def close(self) -> None:
        self.model = None
        self.torch.cuda.empty_cache()
