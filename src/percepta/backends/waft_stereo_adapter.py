"""WAFT-Stereo SynLarge Small adapter using the upstream model API."""

from __future__ import annotations

import sys
import time
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import numpy as np


class WAFTStereoAdapter:
    """Estimate rectified left pixel disparity d = u_left - u_right."""

    def __init__(self, *, source_dir: str, checkpoint: str, model_config: str) -> None:
        source = Path(source_dir).resolve()
        if not (source / "algorithms/waft.py").is_file():
            raise FileNotFoundError(f"WAFT-Stereo source_dir not found: {source}")
        sys.path.insert(0, str(source))
        import timm
        import torch
        from algorithms.waft import WAFT
        from bridgedepth.config import get_cfg
        from peft import PeftModel

        if not torch.cuda.is_available():
            raise RuntimeError("WAFT-Stereo requires CUDA")
        config = get_cfg()
        config.merge_from_file(model_config)
        config.freeze()
        create_model = timm.create_model

        def create_without_pretrained(name, **kwargs):
            # The strict full checkpoint supplies all encoder and decoder tensors.
            kwargs["pretrained"] = False
            return create_model(name, **kwargs)

        with patch.object(timm, "create_model", create_without_pretrained):
            model = WAFT(config)
        # The training archive includes an unused config dict subclass. Restore its
        # data as a standard dictionary while retaining the weights-only loader.
        with torch.serialization.safe_globals([(OrderedDict, "bridgedepth.config.config.CfgNode")]):
            archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(archive.get("model", archive), strict=True)
        self.model = model.to("cuda").eval()
        for module in list(self.model.modules()):
            if isinstance(module, PeftModel):
                module.merge_and_unload()
        self.torch = torch
        self._info = {
            "model": "WAFT-Stereo SynLarge Small",
            "device": "cuda:0",
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "max_disp": config.WAFT.MAX_DISP,
        }

    def infer_pair(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Map rectified RGB to original-grid left disparity in pixels."""
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            sample = {
                name: torch.as_tensor(image.copy(), device="cuda").float().permute(2, 0, 1)[None]
                for name, image in (("img1", left), ("img2", right))
            }
            disparity = self.model(sample)["disp_pred"].float().cpu().numpy()
        self._info["inference_ms"] = (time.perf_counter() - started) * 1000
        self._info["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated())
        if disparity.shape != (1, *left.shape[:2]):
            raise RuntimeError(f"Unexpected WAFT disparity shape: {disparity.shape}")
        return np.ascontiguousarray(disparity[0], dtype=np.float32)

    def describe(self) -> dict:
        return dict(self._info)

    def close(self) -> None:
        self.model = None
        self.torch.cuda.empty_cache()
