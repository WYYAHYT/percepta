"""Run the WildDet3D adapter in an isolated interpreter."""

from __future__ import annotations

import json
import sys
import traceback

from .base import BackendRequestError
from .foundation_stereo_worker import build_backend
from .segmentation_worker import response_stream
from .stereo_protocol import ProtocolError, read_frame, write_frame
from .wilddet3d_protocol import (
    MAX_REQUEST_BYTES,
    WildDet3DResponse,
    decode_request,
    encode_response,
)


class RequestReader:
    def __init__(self, stream):
        self.stream = stream

    def read(self, size: int) -> bytes:
        if size > MAX_REQUEST_BYTES:
            raise ProtocolError("WildDet3D request exceeds length limit")
        return self.stream.read(size)


def serve(config: dict, stdin, stdout) -> int:
    try:
        backend = build_backend(config)
        write_frame(stdout, encode_response(WildDet3DResponse("ready")))
        reader = RequestReader(stdin)
        while (payload := read_frame(reader)) is not None:
            request = decode_request(payload)
            if request is None:
                break
            try:
                result = WildDet3DResponse("ok", backend.infer(request))
            except BackendRequestError as exc:
                result = WildDet3DResponse("invalid_request", error=str(exc)[:8192])
            write_frame(stdout, encode_response(result))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        try:
            write_frame(stdout, encode_response(WildDet3DResponse("error", error=f"{type(exc).__name__}: {exc}"[:8192])))
        except (OSError, ProtocolError):
            pass
        return 1
    return 0


if __name__ == "__main__":
    with response_stream() as wire:
        raise SystemExit(serve(json.loads(sys.argv[1]), sys.stdin.buffer, wire))
