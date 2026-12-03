"""Run the official SAM 3.1 predictor on in-memory single-frame inputs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ..schema import Prompt
from .base import BackendRequestError, BackendUnavailable


class Sam31Adapter:
    name = "sam3_1"

    def __init__(self, *, checkpoint: str, device: str, source_dir: str):
        source = Path(source_dir).resolve()
        if not (source / "sam3/model_builder.py").is_file():
            raise BackendUnavailable(f"official SAM 3.1 source not prepared at {source}")

        import torch

        target = torch.device(device)
        if target.type != "cuda" or not torch.cuda.is_available():
            raise BackendUnavailable("SAM 3.1 requires a CUDA device")
        if target.index is not None:
            torch.cuda.set_device(target)
        if not torch.cuda.is_bf16_supported():
            raise BackendUnavailable("SAM 3.1 requires CUDA bfloat16 support")

        sys.path.insert(0, str(source))
        from sam3.model_builder import build_sam3_predictor

        self.predictor = build_sam3_predictor(
            version="sam3.1",
            checkpoint_path=checkpoint,
            use_fa3=False,
            async_loading_frames=False,
        )
        self.image: Image.Image | None = None

    def set_image(self, image_rgb: np.ndarray, depth: np.ndarray | None = None) -> None:
        self.image = Image.fromarray(image_rgb)

    def segment(self, prompt: Prompt) -> tuple[np.ndarray, None, np.ndarray]:
        """Return masks on the source image grid so Percepta derives exclusive box edges."""
        if self.image is None:
            raise BackendUnavailable("no SAM 3.1 frame prepared")
        width, height = self.image.size
        arguments = self._prompt_arguments(prompt, width, height)
        handle = self.predictor.handle_request
        # Point prompts mutate tracking state. A separate one-frame session keeps
        # them independent of all other points, text prompts and box prompts.
        session_id = handle({"type": "start_session", "resource_path": [self.image]})["session_id"]
        try:
            if prompt.type == "point":
                # SAM 3.1 merges point masks only into frames already in the cache.
                state = self.predictor._get_session(session_id)["state"]
                state["cached_frame_outputs"].setdefault(0, {})
            response = handle({
                "type": "add_prompt", "session_id": session_id, "frame_index": 0, **arguments,
            })
        finally:
            handle({"type": "close_session", "session_id": session_id})

        output = response.get("outputs")
        if response.get("frame_index") != 0 or not isinstance(output, dict):
            raise BackendUnavailable("SAM 3.1 returned no result for the source frame")
        try:
            masks = np.asarray(output.get("out_binary_masks"))
            scores = np.asarray(output.get("out_probs"), dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BackendUnavailable("SAM 3.1 returned unreadable masks or scores") from exc
        if (
            masks.ndim != 3 or masks.shape[1:] != (height, width) or masks.dtype != np.bool_
            or scores.shape != (len(masks),) or not np.all(np.isfinite(scores))
            or np.any((scores < 0) | (scores > 1))
        ):
            raise BackendUnavailable("SAM 3.1 returned invalid masks or scores")
        return masks, None, scores

    @staticmethod
    def _prompt_arguments(prompt: Prompt, width: int, height: int) -> dict:
        """Use normalized (u / W, v / H) points and top-left xywh boxes."""
        if prompt.type == "text":
            return {"text": prompt.text}
        if prompt.type == "point":
            u, v = prompt.point
            if not 0 <= u < width or not 0 <= v < height:
                raise BackendRequestError("point must be inside its source image")
            return {"points": [[u / width, v / height]], "point_labels": [int(prompt.label)], "obj_id": 1}

        cx, cy, box_width, box_height = prompt.box
        left = max(0.0, cx - box_width / 2)
        right = min(1.0, cx + box_width / 2)
        top = max(0.0, cy - box_height / 2)
        bottom = min(1.0, cy + box_height / 2)
        if right <= left or bottom <= top:
            raise BackendRequestError("box must cover a nonempty region of its source image")
        return {
            "bounding_boxes": [[left, top, right - left, bottom - top]],
            "bounding_box_labels": [int(prompt.label)],
        }

    def close(self) -> None:
        if self.predictor is not None:
            self.predictor.shutdown()
            self.predictor = None
        self.image = None
