"""Configured image segmentation tools backed by isolated workers."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from ..backends.base import BackendRequestError, BackendUnavailable
from ..backends.subprocess_backend import SubprocessBackend
from ..schema import Percept, Prompt, ToolCapabilities, ToolContext
from ..weights import WeightError, resolve_weights
from .base import BaseTool, ToolUnavailable, apply_top_k, make_observation, make_percept


class SegmentationTool(BaseTool):
    """Apply the shared segmenter protocol, then encode the result for Percepta."""

    kind = "segmenter"
    version = "0.1.0"
    runtime: str
    model: str
    adapter: str
    prompt_types: tuple[str, ...]
    assets: tuple[str, ...] = ()
    worker_module = "percepta.backends.segmentation_worker"
    backend_type = SubprocessBackend

    def __init__(self) -> None:
        super().__init__()
        self._backend: SubprocessBackend | None = None
        self._model_sha256: str | None = None

    def capabilities(self) -> ToolCapabilities:
        return ToolCapabilities(
            kind="segmenter", prompts=set(self.prompt_types), masks=True, boxes=True,
            points="point" in self.prompt_types,
        )

    def load(self, config: dict[str, Any]) -> None:
        arguments = dict(config.get("adapter_options") or {})
        try:
            for key in ("checkpoint", *self.assets):
                spec = resolve_weights(
                    config.get(key), expected_sha256=config.get(f"{key}_sha256"),
                    verify=config.get("verify_weights", "if-declared"), what=f"{self.name} {key}",
                )
                if spec.path is None:
                    raise WeightError(f"{self.name} requires a local {key}")
                arguments[key] = str(spec.path)
                if key == "checkpoint":
                    self._model_sha256 = spec.observed_sha256
            self._backend = self.backend_type(
                python=config.get("python", f"uv_envs/{self.runtime}/.venv/bin/python"),
                module=self.worker_module,
                config={"backend_factory": self.adapter, "backend_args": {
                    **arguments, "device": config.get("device", "cuda"),
                }},
                timeout_s=config.get("timeout_s", 120),
                cuda_visible_devices=config.get("cuda_visible_devices"),
                env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "YOLO_AUTOINSTALL": "false"},
            )
        except (WeightError, ValueError) as exc:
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
        results = []
        for camera, image in sorted(ctx.images.items()):
            started = time.perf_counter()
            try:
                backend.set_image(image)
            except (BackendRequestError, BackendUnavailable) as exc:
                results.extend(self._percept(ctx, camera, prompt, started, error=exc) for prompt in prompts)
                continue
            for prompt in prompts:
                try:
                    output = backend.segment(prompt)
                except (BackendRequestError, BackendUnavailable) as exc:
                    results.append(self._percept(ctx, camera, prompt, started, error=exc))
                else:
                    results.append(self._percept(ctx, camera, prompt, started, output))
        return results

    def _percept(
        self, ctx, camera, prompt, started, output=None, *, error=None, extras=None,
    ) -> Percept:
        calibration = ctx.calibration.get(camera)
        provenance = self._provenance(
            ctx, started, camera=camera, prompt=prompt, model=self.model,
            model_sha256=self._model_sha256, calibration_id=calibration.id if calibration else None,
        )
        percept_id = str(uuid.uuid4())
        extras = dict(extras or {})
        if error is not None:
            status = "unavailable" if isinstance(error, BackendUnavailable) else "invalid_request"
            extras["code"] = "tool_unavailable" if status == "unavailable" else "invalid_request"
            return make_percept(
                percept_id=percept_id, status=status, camera=camera, provenance=provenance,
                message=str(error), extras=extras,
            )
        masks, boxes, scores = output
        if len(masks) and masks.shape[1:] != ctx.images[camera].shape[:2]:
            raise ToolUnavailable("segmentation worker returned masks off the source image grid")
        observations = apply_top_k([
            make_observation(
                mask, float(scores[index]), version_percept_id=percept_id, index=index,
                encoding=ctx.options.masks, label=prompt.text or prompt.type,
                box_xyxy=None if boxes is None else boxes[index],
            )
            for index, mask in enumerate(masks) if mask.any()
        ], prompt)
        return make_percept(
            percept_id=percept_id, status="ok" if observations else "not_found", camera=camera,
            provenance=provenance, observations=observations, extras=extras,
        )


class YoloE26Tool(SegmentationTool):
    name = "yoloe_26"
    runtime = "yoloe-26"
    model = "YOLOE-26s-seg"
    adapter = "percepta.backends.segmentation_adapters:YoloE26Adapter"
    prompt_types = ("text",)
    assets = ("text_encoder",)


class Yolo26SegTool(SegmentationTool):
    name = "yolo26_seg"
    runtime = "yolo26-seg"
    model = "YOLO26n-seg"
    adapter = "percepta.backends.segmentation_adapters:Yolo26SegAdapter"
    prompt_types = ("text",)


class Sam2Tool(SegmentationTool):
    name = "sam2"
    runtime = "sam2"
    model = "SAM 2.1 Hiera Small"
    adapter = "percepta.backends.segmentation_adapters:Sam2Adapter"
    prompt_types = ("point", "box")
    assets = ("model_config",)


class GroundedSam2Tool(Sam2Tool):
    name = "grounded_sam2"
    runtime = "grounded-sam2"
    model = "Grounding DINO Tiny + SAM 2.1 Hiera Small"
    adapter = "percepta.backends.segmentation_adapters:GroundedSam2Adapter"
    prompt_types = ("text",)
    assets = ("model_config", "detector_checkpoint")

    def load(self, config: dict[str, Any]) -> None:
        # Transformers loads tokenizer and preprocessing files from the pinned snapshot.
        detector = config.get("detector_checkpoint")
        if detector is not None and Path(detector).suffix != ".safetensors":
            raise ToolUnavailable("Grounded SAM 2 requires a local detector .safetensors file")
        super().load(config)
