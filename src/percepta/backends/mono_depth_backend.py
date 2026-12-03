"""Resident subprocess for a calibrated or uncalibrated RGB depth estimator."""

from __future__ import annotations

import time

import numpy as np

from .base import BackendRequestError
from .foundation_stereo_backend import FoundationStereoBackend, _DeadlinePipe
from .mono_depth_protocol import (
    MAX_RESPONSE_BYTES,
    MonoDepthRequest,
    decode_response,
    encode_request,
)
from .stereo_protocol import ProtocolError, write_frame


class MonoDepthBackend(FoundationStereoBackend):
    name = "mono_depth"
    worker_module = "percepta.backends.mono_depth_worker"
    response_limit = MAX_RESPONSE_BYTES
    response_decoder = staticmethod(decode_response)

    @staticmethod
    def shutdown_payload() -> bytes:
        return encode_request(MonoDepthRequest())

    def infer(self, image: np.ndarray, intrinsics: np.ndarray | None) -> np.ndarray:
        """Return optical-axis depth in metres on the input RGB grid.

        The supplied K maps camera-frame points by ``uv_h = K @ p_cam``.
        """
        try:
            payload = encode_request(MonoDepthRequest(image, intrinsics))
        except ProtocolError as exc:
            raise BackendRequestError(str(exc)) from exc
        with self._lock:
            self._start_locked()
            deadline = time.monotonic() + self.timeout_s
            try:
                write_frame(_DeadlinePipe(self._process.stdin.fileno(), deadline), payload)
                response = self._receive(deadline)
                if response.status != "invalid_request":
                    if response.status != "ok" or response.depth.shape != image.shape[:2]:
                        raise ProtocolError("expected mono depth on the input image grid")
                    self._info = response.diagnostics
                    return response.depth
            except Exception as exc:
                raise self._fail(exc) from exc
        raise BackendRequestError(response.error)
