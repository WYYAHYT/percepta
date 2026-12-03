"""Bounded worker frames for one RGB image and camera +Z depth in metres."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._calibration import pinhole_intrinsics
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

REQUEST_MAGIC = b"MDPQ"
RESPONSE_MAGIC = b"MDPR"
MAX_REQUEST_BYTES = HEADER.size + MAX_METADATA_BYTES + 3 * MAX_PIXELS
MAX_RESPONSE_BYTES = HEADER.size + MAX_METADATA_BYTES + 4 * MAX_PIXELS


@dataclass
class MonoDepthRequest:
    image: np.ndarray | None = None
    intrinsics: np.ndarray | None = None


@dataclass
class MonoDepthResponse:
    status: str
    depth: np.ndarray | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _intrinsics(value) -> np.ndarray | None:
    if value is None:
        return None
    try:
        return pinhole_intrinsics(value)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc


def encode_request(frame: MonoDepthRequest) -> bytes:
    image = frame.image
    if image is None and frame.intrinsics is None:
        return _pack(REQUEST_MAGIC, {"op": "shutdown"})
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        raise ProtocolError("mono depth requires a uint8 RGB image (H,W,3)")
    height, width = image.shape[:2]
    _pixels(height, width)
    K = _intrinsics(frame.intrinsics)
    return _pack(REQUEST_MAGIC, {"op": "infer", "K": None if K is None else K.tolist()},
                 height, width, image.tobytes())


def decode_request(payload: bytes) -> MonoDepthRequest:
    meta, height, width, raw = _unpack(payload, REQUEST_MAGIC, MAX_REQUEST_BYTES)
    if meta == {"op": "shutdown"} and not (height or width or raw):
        return MonoDepthRequest()
    if set(meta) != {"op", "K"} or meta["op"] != "infer":
        raise ProtocolError("invalid mono depth operation or fields")
    _exact_size(raw, _pixels(height, width) * 3)
    image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
    return MonoDepthRequest(image, _intrinsics(meta["K"]))


def _valid_depth(depth) -> bool:
    return (isinstance(depth, np.ndarray) and depth.dtype == np.float32 and depth.ndim == 2
            and np.isfinite(depth).all() and not np.any(depth < 0))


def encode_response(frame: MonoDepthResponse) -> bytes:
    depth = frame.depth
    if frame.status == "ok" and frame.error is None and _valid_depth(depth):
        height, width = depth.shape
        _pixels(height, width)
        return _pack(RESPONSE_MAGIC, {"status": "ok", "depth_unit": "m", "diagnostics": frame.diagnostics},
                     height, width, depth.astype("<f4", copy=False).tobytes())
    if depth is None and frame.status == "ready" and frame.error is None:
        return _pack(RESPONSE_MAGIC, {"status": "ready", "diagnostics": frame.diagnostics})
    if depth is None and frame.status in {"error", "invalid_request"} and frame.error:
        return _pack(RESPONSE_MAGIC, {"status": frame.status, "error": frame.error})
    raise ProtocolError("invalid mono depth response")


def decode_response(payload: bytes) -> MonoDepthResponse:
    meta, height, width, raw = _unpack(payload, RESPONSE_MAGIC, MAX_RESPONSE_BYTES)
    status = meta.get("status")
    diagnostics = meta.get("diagnostics")
    if status == "ok" and set(meta) == {"status", "depth_unit", "diagnostics"}:
        if meta["depth_unit"] != "m" or not isinstance(diagnostics, dict):
            raise ProtocolError("invalid mono depth unit or diagnostics")
        _exact_size(raw, _pixels(height, width) * 4)
        depth = np.frombuffer(raw, dtype="<f4").reshape(height, width).astype(np.float32, copy=True)
        if not _valid_depth(depth):
            raise ProtocolError("depth must be finite nonnegative float32 (H,W)")
        return MonoDepthResponse("ok", depth, diagnostics)
    if height or width or raw:
        raise ProtocolError("control response cannot contain depth")
    if status == "ready" and set(meta) == {"status", "diagnostics"} and isinstance(diagnostics, dict):
        return MonoDepthResponse("ready", diagnostics=diagnostics)
    if status in ("error", "invalid_request") and set(meta) == {"status", "error"}:
        if isinstance(meta["error"], str) and meta["error"]:
            return MonoDepthResponse(status, error=meta["error"])
    raise ProtocolError("invalid mono depth response fields")
