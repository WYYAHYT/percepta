"""Resident subprocess for WildDet3D 2D boxes and camera-frame cuboids."""

from __future__ import annotations

import time

import numpy as np

from .base import BackendRequestError
from .foundation_stereo_backend import FoundationStereoBackend, _DeadlinePipe
from .stereo_protocol import ProtocolError, write_frame
from .wilddet3d_protocol import (
    MAX_RESPONSE_BYTES,
    WildDet3DRequest,
    decode_response,
    encode_request,
)


class WildDet3DBackend(FoundationStereoBackend):
    name = "wilddet3d"
    worker_module = "percepta.backends.wilddet3d_worker"
    response_limit = MAX_RESPONSE_BYTES
    response_decoder = staticmethod(decode_response)

    def _worker_env(self) -> dict[str, str]:
        env = super()._worker_env()
        # Keep the supplied camera intrinsics and the upstream ranking defaults.
        env["SAM3_USE_PRED_K"] = "0"
        env["WILDDET3D_CONF_WEIGHT"] = "0.5"
        return env

    @staticmethod
    def shutdown_payload() -> bytes:
        return encode_request(None)

    def infer(self, request: WildDet3DRequest) -> np.ndarray:
        """Return source-pixel xyxy, combined score, and 8 OpenCV camera-frame vertices in metres."""
        try:
            payload = encode_request(request)
        except ProtocolError as exc:
            raise BackendRequestError(str(exc)) from exc
        with self._lock:
            self._start_locked()
            deadline = time.monotonic() + self.timeout_s
            try:
                write_frame(_DeadlinePipe(self._process.stdin.fileno(), deadline), payload)
                response = self._receive(deadline)
                if response.status != "invalid_request":
                    if response.status != "ok":
                        raise ProtocolError("expected WildDet3D inference response")
                    return response.detections
            except Exception as exc:
                raise self._fail(exc) from exc
        raise BackendRequestError(response.error)
