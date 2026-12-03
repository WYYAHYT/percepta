"""Isolated worker for SAM-V joint inference."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

from ..schema import Prompt
from .base import BackendRequestError
from .protocol import (
    ProtocolError,
    ResponseFrame,
    decode_request,
    encode_response,
    read_frame,
    write_frame,
)
from .sam_v_backend import MAX_VIEW_PIXELS, MAX_VIEWS
from .segmentation_worker import response_stream
from .worker import build_backend


class SamVAdapter:
    """Run the upstream Stage 2 point-prompt inference functions."""

    def __init__(
        self, *, checkpoint: str, sam_checkpoint: str, vggt_checkpoint: str,
        device: str, source_dir: str, amp_dtype: str = "fp16",
        sam_encode_chunk: int = 2,
    ):
        import torch

        source = Path(source_dir).resolve()
        for path in (
            "model/sam_vggt_model.py", "submodules/sam-hq/segment_anything",
            "submodules/vggt/vggt",
        ):
            if not (source / path).exists():
                raise RuntimeError(f"SAM-V upstream source is missing {source / path}")
        sys.path.insert(0, str(source))
        from benchmarks.compare_baseline_sam2 import infer_samvggt, load_samvggt_checkpoint
        from demos.web.inference import build_sample_from_image_arrays
        from model.sam_vggt_model import build_sam_vggt

        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.build_sample = build_sample_from_image_arrays
        self.infer = infer_samvggt
        self.model = build_sam_vggt(
            device=str(self.device), sam_model_type="vit_h", sam_checkpoint=sam_checkpoint,
            vggt_checkpoint=vggt_checkpoint, sam_encode_chunk=sam_encode_chunk,
        )
        load_samvggt_checkpoint(self.model, checkpoint, self.device)
        self.model.eval()

    def segment_views(self, images: list[np.ndarray], source: int, prompt: Prompt):
        import torch

        u, v = prompt.point
        sample = self.build_sample(
            [str(index) for index in range(len(images))], images,
            [{"frame_index": source, "x": u, "y": v, "label": int(prompt.label)}],
        )
        result = self.infer(self.model, sample, device=self.device, amp_dtype=self.amp_dtype)
        masks, scores = [], []
        for probabilities, image in zip(result["pred_scores"], images, strict=True):
            values = torch.nn.functional.interpolate(
                torch.from_numpy(probabilities)[None, None], size=image.shape[:2],
                mode="bilinear", align_corners=False,
            )[0, 0].numpy()
            mask = values >= 0.5
            masks.append(mask)
            scores.append(float(values[mask].mean()) if mask.any() else 0.0)
        return masks, np.asarray(scores, dtype=np.float32)

    def close(self) -> None:
        self.model = None


def _segment(adapter, frame) -> ResponseFrame:
    metadata = json.loads(frame.prompt_json)
    shapes = metadata["shapes"]
    if not isinstance(shapes, list) or not 2 <= len(shapes) <= MAX_VIEWS:
        raise BackendRequestError("SAM-V requires between 2 and 16 images")
    if any(
        not isinstance(shape, list) or len(shape) != 2
        or any(type(dim) is not int or dim <= 0 for dim in shape)
        for shape in shapes
    ):
        raise BackendRequestError("invalid SAM-V view dimensions")
    max_h, max_w = max(h for h, _ in shapes), max(w for _, w in shapes)
    total = sum(h * w for h, w in shapes)
    if (
        max(total, len(shapes) * max_h * max_w) > MAX_VIEW_PIXELS
        or frame.image is None or frame.image.shape != (total, 1, 3)
        or frame.depth is not None
    ):
        raise BackendRequestError("SAM-V RGB payload does not match the view dimensions")
    source = metadata["source"]
    prompt = Prompt.model_validate(metadata["prompt"])
    if type(source) is not int or not 0 <= source < len(shapes) or prompt.type != "point":
        raise BackendRequestError("SAM-V requires a point in a source view")
    u, v = prompt.point
    height, width = shapes[source]
    if not 0 <= u < width or not 0 <= v < height:
        raise BackendRequestError("SAM-V point is outside its source view")
    images = []
    offset = 0
    for height, width in shapes:
        end = offset + height * width
        images.append(frame.image[offset:end].reshape(height, width, 3))
        offset = end
    masks, scores = adapter.segment_views(images, source, prompt)
    padded = np.zeros((len(images), max_h, max_w), dtype=bool)
    for index, (mask, (height, width)) in enumerate(zip(masks, shapes, strict=True)):
        if mask.shape != (height, width):
            raise RuntimeError("SAM-V adapter mask does not match its view")
        padded[index, :height, :width] = mask
    return ResponseFrame(status="ok", masks=padded, scores=scores)


def _serve(config, stdin, stdout) -> int:
    try:
        adapter = build_backend(config)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        write_frame(stdout, encode_response(ResponseFrame(
            status="error", error=str(exc), error_kind="unavailable",
        )))
        return 1
    try:
        write_frame(stdout, encode_response(ResponseFrame(status="ready")))
        while (payload := read_frame(stdin)) is not None:
            try:
                frame = decode_request(payload)
                if frame.shutdown:
                    return 0
                response = _segment(adapter, frame)
            except (BackendRequestError, ProtocolError, KeyError, TypeError, ValueError) as exc:
                response = ResponseFrame(status="error", error=str(exc), error_kind="invalid_request")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = ResponseFrame(status="error", error=str(exc), error_kind="unavailable")
            write_frame(stdout, encode_response(response))
        return 0
    finally:
        adapter.close()


if __name__ == "__main__":
    with response_stream() as wire:
        raise SystemExit(_serve(json.loads(sys.argv[1]), sys.stdin.buffer, wire))
