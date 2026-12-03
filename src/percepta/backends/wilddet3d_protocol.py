"""Bounded transport for prompted RGB-to-cuboid inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._calibration import pinhole_intrinsics
from ..schema import Prompt
from .stereo_protocol import (
    HEADER,
    MAX_METADATA_BYTES,
    MAX_PIXELS,
    ProtocolError,
    _exact_size,
    _pack,
    _pixels,
    _unpack,
)

REQUEST_MAGIC = b"W3DQ"
RESPONSE_MAGIC = b"W3DR"
MAX_REQUEST_BYTES = HEADER.size + MAX_METADATA_BYTES + 7 * MAX_PIXELS
MAX_DETECTIONS = 1000
DETECTION_VALUES = 4 + 1 + 8 * 3
MAX_RESPONSE_BYTES = HEADER.size + MAX_METADATA_BYTES + MAX_DETECTIONS * DETECTION_VALUES * 4


@dataclass
class WildDet3DRequest:
    image: np.ndarray
    prompt: Prompt
    intrinsics: np.ndarray | None = None
    depth: np.ndarray | None = None


@dataclass
class WildDet3DResponse:
    status: str
    detections: np.ndarray | None = None
    error: str | None = None

    @property
    def diagnostics(self) -> dict:
        return {}


def _validate_intrinsics(intrinsics):
    if intrinsics is None:
        return None
    try:
        return pinhole_intrinsics(intrinsics)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc


def encode_request(frame: WildDet3DRequest | None) -> bytes:
    if frame is None:
        return _pack(REQUEST_MAGIC, {"op": "shutdown"})
    image, depth = frame.image, frame.depth
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ProtocolError("WildDet3D requires a uint8 RGB image")
    height, width = image.shape[:2]
    _pixels(height, width)
    intrinsics = _validate_intrinsics(frame.intrinsics)
    raw = image.tobytes()
    if depth is not None:
        if depth.shape != (height, width) or not np.isfinite(depth).all() or np.any(depth < 0):
            raise ProtocolError("WildDet3D depth must be finite nonnegative metres on the RGB grid")
        if intrinsics is None:
            raise ProtocolError("WildDet3D depth requires camera intrinsics")
        raw += depth.astype("<f4", copy=False).tobytes()
    return _pack(REQUEST_MAGIC, {
        "op": "infer",
        "prompt": frame.prompt.model_dump(mode="json"),
        "K": None if intrinsics is None else intrinsics.tolist(),
        "depth": depth is not None,
    }, height, width, raw)


def decode_request(payload: bytes) -> WildDet3DRequest | None:
    meta, height, width, raw = _unpack(payload, REQUEST_MAGIC, MAX_REQUEST_BYTES)
    if meta == {"op": "shutdown"} and not (height or width or raw):
        return None
    if set(meta) != {"op", "prompt", "K", "depth"} or meta["op"] != "infer" or type(meta["depth"]) is not bool:
        raise ProtocolError("invalid WildDet3D request")
    count = _pixels(height, width)
    _exact_size(raw, count * (7 if meta["depth"] else 3))
    image = np.frombuffer(raw[:count * 3], dtype=np.uint8).reshape(height, width, 3)
    intrinsics = _validate_intrinsics(meta["K"])
    depth = None
    if meta["depth"]:
        depth = np.frombuffer(raw[count * 3:], dtype="<f4").reshape(height, width)
        if intrinsics is None or not np.isfinite(depth).all() or np.any(depth < 0):
            raise ProtocolError("invalid calibrated depth")
    try:
        prompt = Prompt.model_validate(meta["prompt"])
    except ValueError as exc:
        raise ProtocolError("invalid WildDet3D prompt") from exc
    return WildDet3DRequest(image, prompt, intrinsics, depth)


def encode_response(frame: WildDet3DResponse) -> bytes:
    if frame.status == "ok" and frame.error is None and frame.detections is not None:
        detections = np.asarray(frame.detections, dtype="<f4")
        if (detections.ndim != 2 or detections.shape[1] != DETECTION_VALUES
                or len(detections) > MAX_DETECTIONS or not np.isfinite(detections).all()):
            raise ProtocolError("invalid WildDet3D detections")
        return _pack(RESPONSE_MAGIC, {"status": "ok"}, len(detections), DETECTION_VALUES, detections.tobytes())
    if frame.status == "ready" and frame.error is None and frame.detections is None:
        return _pack(RESPONSE_MAGIC, {"status": "ready"})
    if frame.status in {"error", "invalid_request"} and frame.error and frame.detections is None:
        return _pack(RESPONSE_MAGIC, {"status": frame.status, "error": frame.error})
    raise ProtocolError("invalid WildDet3D response")


def decode_response(payload: bytes) -> WildDet3DResponse:
    meta, rows, columns, raw = _unpack(payload, RESPONSE_MAGIC, MAX_RESPONSE_BYTES)
    if meta == {"status": "ok"} and columns == DETECTION_VALUES and rows <= MAX_DETECTIONS:
        _exact_size(raw, rows * columns * 4)
        detections = np.frombuffer(raw, dtype="<f4").reshape(rows, columns).copy()
        if not np.isfinite(detections).all():
            raise ProtocolError("non-finite WildDet3D detections")
        return WildDet3DResponse("ok", detections)
    if rows or columns or raw:
        raise ProtocolError("invalid WildDet3D control payload")
    if meta == {"status": "ready"}:
        return WildDet3DResponse("ready")
    if (set(meta) == {"status", "error"} and meta["status"] in ("error", "invalid_request")
            and isinstance(meta["error"], str) and meta["error"]):
        return WildDet3DResponse(meta["status"], error=meta["error"])
    raise ProtocolError("invalid WildDet3D response")
