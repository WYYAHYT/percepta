"""WildDet3D upstream adapter for an isolated CUDA worker."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .base import BackendRequestError
from .wilddet3d_protocol import DETECTION_VALUES, MAX_DETECTIONS, WildDet3DRequest


def _prompt_arguments(request: WildDet3DRequest) -> dict:
    """Map Percepta prompts to upstream source pixels, xy = (u, v)."""
    prompt = request.prompt
    height, width = request.image.shape[:2]
    if prompt.type == "text":
        return {"input_texts": [prompt.text]}
    if not prompt.label:
        raise BackendRequestError("WildDet3D requires a positive box or point prompt")
    if prompt.type == "point":
        u, v = prompt.point
        if not (0 <= u < width and 0 <= v < height):
            raise BackendRequestError("WildDet3D point lies outside the image")
        return {"input_points": [[(u, v, 1)]], "prompt_text": "geometric"}
    cx, cy, w, h = prompt.box
    box = [
        max(0.0, cx - w / 2) * width,
        max(0.0, cy - h / 2) * height,
        min(1.0, cx + w / 2) * width,
        min(1.0, cy + h / 2) * height,
    ]
    return {"input_boxes": [box], "prompt_text": "geometric"}


class WildDet3DAdapter:
    def __init__(self, *, source_dir: str, utils3d_source_dir: str, checkpoint: str, device: str) -> None:
        source = Path(source_dir)
        if not (source / "wilddet3d" / "inference.py").is_file():
            raise FileNotFoundError(f"WildDet3D checkout missing at {source}")
        utils3d_source = Path(utils3d_source_dir)
        if not (utils3d_source / "utils3d" / "__init__.py").is_file():
            raise FileNotFoundError(f"utils3d checkout missing at {utils3d_source}")
        sys.path[:0] = [str(source), str(utils3d_source)]
        import torch
        from vis4d.data.const import AxisMode
        from vis4d.op.box.box3d import boxes3d_to_corners
        from wilddet3d import build_model, preprocess

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("WildDet3D requires a CUDA device")
        torch.cuda.set_device(self.device.index if self.device.index is not None else 0)
        self.model = build_model(
            checkpoint=checkpoint, device=device, skip_pretrained=True,
            score_threshold=0.0, score_3d_threshold=0.0, use_depth_input_test=True,
            canonical_rotation=True,
        )
        self.torch = torch
        self.preprocess = preprocess
        self.boxes3d_to_corners = boxes3d_to_corners
        self.camera_axes = AxisMode.OPENCV

    def infer(self, request: WildDet3DRequest) -> np.ndarray:
        """Return 2D source pixels and metres in OpenCV camera frame.

        Vis4D rotates each local cuboid corner and adds its camera-frame center,
        i.e. p_cam = R_cam_box @ p_box + center_cam.
        """
        arguments = _prompt_arguments(request)
        with self.torch.inference_mode():
            data = self.preprocess(request.image, request.intrinsics, depth=request.depth)
            depth = data.get("depth_gt")
            boxes, boxes3d, scores, _, _, _, _ = self.model(
                images=data["images"].to(self.device),
                intrinsics=data["intrinsics"].to(self.device)[None],
                input_hw=[data["input_hw"]],
                original_hw=[data["original_hw"]],
                padding=[data["padding"]],
                depth_gt=None if depth is None else depth.to(self.device),
                **arguments,
            )
            if not len(scores[0]):
                return np.empty((0, DETECTION_VALUES), dtype=np.float32)
            corners = self.boxes3d_to_corners(boxes3d[0].float(), self.camera_axes)
            all_rows = self.torch.cat((boxes[0], scores[0][:, None], corners.flatten(1)), dim=1)
            order = scores[0].argsort(descending=True, stable=True)[:MAX_DETECTIONS]
            return all_rows[order].float().cpu().numpy()
