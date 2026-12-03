"""Single-image depth plugins with a shared metric-depth worker contract."""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..backends.base import BackendRequestError, BackendUnavailable
from ..backends.mono_depth_backend import MonoDepthBackend
from ..masks import encode_depth
from ..schema import DepthRef, Percept, Prompt, ToolCapabilities, ToolContext
from ..weights import WeightError, resolve_weights
from .base import BaseTool, ToolUnavailable, make_percept

MODELS = {
    "yolo26-depth": "YOLO26n-depth",
    "da3metric": "DA3Metric-Large",
    "depth-anything-v2-metric": "Depth Anything V2 Metric Hypersim Small",
    "moge3": "MoGe-3 ViT-L",
    "optigeo": "OptiGeo",
    "depth-pro-2": "Depth Pro 2 Small",
}


class MonoDepthTool(BaseTool):
    """Publish depth for downstream fusion and return one status per camera."""

    name = "mono_depth"
    version = "0.1.0"
    kind = "depth"

    def __init__(self) -> None:
        super().__init__()
        self._backend: MonoDepthBackend | None = None
        self._model = ""
        self._model_sha256: str | None = None

    def capabilities(self) -> ToolCapabilities:
        return ToolCapabilities(kind="depth", depth=True)

    def load(self, config: dict) -> None:
        super().load(config)
        model = self.config.get("model")
        if model not in MODELS:
            raise ToolUnavailable(f"unknown mono depth model: {model!r}")
        verify = self.config.get("verify_weights", "if-declared")
        try:
            checkpoint = resolve_weights(self.config.get("checkpoint"), config=self.config, verify=verify)
            if checkpoint.path is None:
                raise WeightError("mono depth requires a local checkpoint")
            arguments = {"model": model, "checkpoint": str(checkpoint.path)}
            source = self.config.get("source_dir")
            if source:
                arguments["source_dir"] = str(Path(source).resolve())
            support = self.config.get("support_source_dirs", [])
            if not isinstance(support, list) or not all(isinstance(path, str) for path in support):
                raise WeightError("support_source_dirs must be a list of local source paths")
            arguments["support_source_dirs"] = [str(Path(path).resolve()) for path in support]
            if model == "da3metric":
                path = self.config.get("model_config", checkpoint.path.with_name("config.json"))
                model_config = resolve_weights(path, expected_sha256=self.config.get("model_config_sha256"), verify=verify)
                if model_config.path is None:
                    raise WeightError("DA3Metric requires a local model config")
                arguments["model_config"] = str(model_config.path)
            if "device" in self.config:
                arguments["device"] = self.config["device"]
            self._backend = MonoDepthBackend(
                python=self.config.get("python", f"uv_envs/{model}/.venv/bin/python"),
                backend_factory="percepta.backends.mono_depth_adapter:MonoDepthAdapter",
                backend_args=arguments,
                cuda_visible_devices=self.config.get("cuda_visible_devices"),
                startup_timeout_s=self.config.get("startup_timeout_s", 180),
                timeout_s=self.config.get("timeout_s", 120),
            )
            self._backend.start()
        except (WeightError, BackendUnavailable, BackendRequestError) as exc:
            self.close()
            raise ToolUnavailable(str(exc)) from exc
        self._model, self._model_sha256 = MODELS[model], checkpoint.observed_sha256

    def perceive(self, ctx: ToolContext, prompts: list[Prompt]) -> list[Percept]:
        if self._backend is None:
            raise ToolUnavailable("mono depth worker is not loaded")
        result = []
        published = ctx.extras.setdefault("depth_by_camera", {})
        for camera, image in ctx.images.items():
            if camera in published:
                continue
            calibration = ctx.calibration.get(camera)
            if calibration is not None and calibration.depth is not None:
                continue
            started = time.perf_counter()
            K = None if calibration is None else calibration.K
            try:
                depth = self._backend.infer(image, K)
            except BackendRequestError as exc:
                status, message = "invalid_request", str(exc)
                data = {"code": "invalid_depth_input"}
            except BackendUnavailable as exc:
                status, message = "unavailable", str(exc)
                data = {"code": "tool_unavailable"}
            else:
                valid = depth[depth > 0]
                status = "ok" if valid.size else "not_found"
                message = None
                data = {"depth_unit": "m", "valid_fraction": valid.size / depth.size}
                if valid.size:
                    data["median_depth_m"] = float(np.median(valid.astype(np.float64)))
            provenance = self._provenance(
                ctx, started, camera=camera, images={camera: image},
                calibration_id=None if calibration is None else calibration.id,
                model=self._model, model_sha256=self._model_sha256,
            )
            if status == "ok":
                ref = DepthRef(shape=depth.shape, data=encode_depth(depth))
                published[camera] = (ref, provenance)
                if ctx.context.get("return_depth") is True:
                    data["depth"] = ref.model_dump(mode="json")
            result.append(make_percept(
                percept_id=str(uuid4()), status=status, camera=camera,
                provenance=provenance, message=message, extras=data,
            ))
        return result

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
