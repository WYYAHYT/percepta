"""Multi-image SAM-V calls using Percepta's bounded segmentation transport."""

from __future__ import annotations

import json

import numpy as np

from ..schema import Prompt
from .base import BackendRequestError
from .protocol import RequestFrame
from .subprocess_backend import SubprocessBackend

MAX_VIEWS = 16
MAX_VIEW_PIXELS = 4096 * 4096


class SamVBackend(SubprocessBackend):
    """Send the RGB views and source view index together for each point."""

    def segment_views(self, images: list[np.ndarray], source: int, prompt: Prompt):
        shapes = [list(image.shape[:2]) for image in images]
        pixels = sum(height * width for height, width in shapes)
        padded_pixels = len(images) * max(h for h, _ in shapes) * max(w for _, w in shapes)
        if max(pixels, padded_pixels) > MAX_VIEW_PIXELS:
            raise BackendRequestError("SAM-V total views exceed the pixel budget")
        # Pack without counting blank regions as image pixels. The per-view
        # dimensions also define how to crop the padded response mask stack.
        flat = np.concatenate([image.reshape(-1, 1, 3) for image in images], axis=0)
        metadata = json.dumps({"shapes": shapes, "source": source, "prompt": prompt.model_dump()})
        with self._lock:
            self._ensure_running()
            response = self._request(RequestFrame(prompt_json=metadata, image=flat))
            if response.status == "error":
                raise self._map_error(response)
            expected = (len(images), max(h for h, _ in shapes), max(w for _, w in shapes))
            if response.masks is None or response.masks.shape != expected:
                raise self._fail("SAM-V worker returned an invalid mask stack")
        return [
            (mask[:height, :width][None], None, response.scores[index:index + 1])
            for index, (mask, (height, width)) in enumerate(zip(response.masks, shapes, strict=True))
        ]
