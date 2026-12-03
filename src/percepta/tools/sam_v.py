"""Point-prompt instance segmentation over several views of the same scene."""

from __future__ import annotations

import time
import uuid

from ..backends.base import BackendRequestError, BackendUnavailable
from ..backends.sam_v_backend import MAX_VIEWS, SamVBackend
from ..schema import Percept, Prompt, ToolCapabilities, ToolContext
from .base import ToolUnavailable
from .segmentation import SegmentationTool


class SamVTool(SegmentationTool):
    """Associate observations across views of one request."""

    name = "sam_v"
    runtime = "sam-v"
    model = "SAM-V Stage 2"
    adapter = "percepta.backends.sam_v_worker:SamVAdapter"
    prompt_types = ("point",)
    assets = ("sam_checkpoint", "vggt_checkpoint")
    backend_type = SamVBackend
    worker_module = "percepta.backends.sam_v_worker"
    cacheable = False  # The source camera is part of ctx.context.

    def capabilities(self) -> ToolCapabilities:
        return super().capabilities().model_copy(update={"multi_view": True})

    def perceive(self, ctx: ToolContext, prompts: list[Prompt]) -> list[Percept]:
        backend = self._backend
        if backend is None:
            raise ToolUnavailable("SAM-V is not loaded")
        cameras = sorted(ctx.images)
        images = [ctx.images[camera] for camera in cameras]
        source = ctx.context.get("sam_v_prompt_camera")
        results = []
        for prompt in prompts:
            started = time.perf_counter()
            try:
                if not 2 <= len(cameras) <= MAX_VIEWS:
                    raise BackendRequestError(f"SAM-V requires between 2 and {MAX_VIEWS} views")
                if source not in cameras:
                    raise BackendRequestError("context.sam_v_prompt_camera must name the point's source camera")
                if not prompt.label:
                    raise BackendRequestError("SAM-V requires a positive point to identify the instance")
                outputs = backend.segment_views(images, cameras.index(source), prompt)
            except (BackendRequestError, BackendUnavailable) as exc:
                results.extend(self._percept(ctx, camera, prompt, started, error=exc) for camera in cameras)
                continue
            extras = {"instance_group_id": str(uuid.uuid4()), "prompt_camera": source}
            results.extend(
                self._percept(ctx, camera, prompt, started, output, extras=extras)
                for camera, output in zip(cameras, outputs, strict=True)
            )
        return results
