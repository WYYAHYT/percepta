"""Prompted monocular 3D detection with one cuboid per observation."""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..backends.base import BackendRequestError, BackendUnavailable
from ..backends.wilddet3d_backend import WildDet3DBackend
from ..backends.wilddet3d_protocol import WildDet3DRequest
from ..masks import decode_depth
from ..schema import Calibration, Percept, Prompt, ToolCapabilities, ToolContext
from ..weights import WeightError, resolve_weights
from .base import BaseTool, ToolUnavailable, apply_top_k, make_observation, make_percept


def _cuboid(row: np.ndarray, calibration: Calibration | None) -> dict:
    """Use camera corners in metres, or transform p_world = R_world_cam @ p_cam + t."""
    corners = row[5:].astype(np.float64).reshape(8, 3)
    center = corners.mean(axis=0)
    frame = "camera"
    if calibration is not None:
        transform = np.asarray(calibration.T_world_cam)
        corners = corners @ transform[:3, :3].T + transform[:3, 3]
        center = transform[:3, :3] @ center + transform[:3, 3]
        frame = "world"
    return {
        "frame": frame,
        "corners_m": corners.tolist(),
        "centroid_m": center.tolist(),
    }


class WildDet3DTool(BaseTool):
    name = "wilddet3d"
    version = "0.1.0"
    kind = "detector"
    cacheable = False
    model = "WildDet3D Stage 3"
    backend_type = WildDet3DBackend

    def __init__(self) -> None:
        super().__init__()
        self._backend: WildDet3DBackend | None = None
        self._model_sha256: str | None = None

    def capabilities(self) -> ToolCapabilities:
        return ToolCapabilities(
            kind="detector", prompts={"text", "point", "box"}, boxes=True, points=True, geometry=True,
        )

    def load(self, config: dict) -> None:
        try:
            checkpoint = resolve_weights(
                config.get("checkpoint"), config=config, verify=config.get("verify_weights", "if-declared"),
            )
            if checkpoint.path is None:
                raise WeightError("WildDet3D requires a local checkpoint")
            self._backend = self.backend_type(
                python=config.get("python", "uv_envs/wilddet3d/.venv/bin/python"),
                backend_factory="percepta.backends.wilddet3d_adapter:WildDet3DAdapter",
                backend_args={
                    "source_dir": str(Path(config.get("source_dir", "models/WildDet3D")).resolve()),
                    "utils3d_source_dir": str(Path(config.get("utils3d_source_dir", "models/utils3d-optigeo")).resolve()),
                    "checkpoint": str(checkpoint.path),
                    "device": config.get("device", "cuda"),
                },
                hf_cache=config.get("hf_cache"),
                cuda_visible_devices=config.get("cuda_visible_devices"),
                startup_timeout_s=config.get("startup_timeout_s", 300),
                timeout_s=config.get("timeout_s", 120),
            )
            self._backend.start()
            self._model_sha256 = checkpoint.observed_sha256
        except (WeightError, BackendUnavailable, BackendRequestError, ValueError) as exc:
            self.close()
            raise ToolUnavailable(str(exc)) from exc
        super().load(config)

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._loaded = False

    def perceive(self, ctx: ToolContext, prompts: list[Prompt]) -> list[Percept]:
        backend = self._backend
        if backend is None:
            raise ToolUnavailable(f"{self.name} is not loaded")
        result = []
        for camera, image in ctx.images.items():
            calibration = ctx.calibration.get(camera)
            intrinsics = None if calibration is None else np.asarray(calibration.K)
            depth, depth_error = None, None
            if calibration is not None and calibration.depth is not None:
                try:
                    depth = decode_depth(calibration.depth.data, calibration.depth.shape)
                except ValueError as exc:
                    depth_error = str(exc)
            for prompt in prompts:
                started = time.perf_counter()
                percept_id = str(uuid4())
                extras = {}
                observations = []
                message = None
                try:
                    if depth_error:
                        raise BackendRequestError(depth_error)
                    rows = backend.infer(WildDet3DRequest(image, prompt, intrinsics, depth))
                except BackendRequestError as exc:
                    status, message = "invalid_request", str(exc)
                    extras["code"] = "invalid_request"
                except BackendUnavailable as exc:
                    status, message = "unavailable", str(exc)
                    extras["code"] = "tool_unavailable"
                else:
                    by_id = {}
                    for index, row in enumerate(rows):
                        observation = make_observation(
                            None, float(row[4]), version_percept_id=percept_id, index=index,
                            box_xyxy=row[:4], label=prompt.text or prompt.type,
                        )
                        by_id[observation.object_id] = row
                        observations.append(observation)
                    observations = apply_top_k(observations, prompt)
                    status = "ok" if observations else "not_found"
                    extras = {
                        "boxes3d": {
                            observation.object_id: _cuboid(by_id[observation.object_id], calibration)
                            for observation in observations
                        },
                        "intrinsics_source": "assumed" if calibration is None else "calibrated",
                        "depth_source": "monocular" if depth is None else "calibrated",
                    }
                provenance = self._provenance(
                    ctx, started, camera=camera, prompt=prompt, images={camera: image},
                    calibration_id=None if calibration is None else calibration.id,
                    model=self.model, model_sha256=self._model_sha256,
                )
                result.append(make_percept(
                    percept_id=percept_id, status=status, camera=camera, message=message,
                    provenance=provenance, observations=observations, extras=extras,
                ))
        return result
