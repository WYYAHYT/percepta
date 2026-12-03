"""Worker entry point for one model that returns metric camera +Z depth."""

from __future__ import annotations

import json
import os
import sys
import traceback

from .base import BackendRequestError
from .foundation_stereo_worker import build_backend
from .mono_depth_protocol import (
    MAX_REQUEST_BYTES,
    MonoDepthResponse,
    decode_request,
    encode_response,
)
from .stereo_protocol import ProtocolError, read_frame, write_frame


class _RequestReader:
    def __init__(self, stream):
        self.stream = stream

    def read(self, size: int) -> bytes:
        if size > MAX_REQUEST_BYTES:
            raise ProtocolError("mono depth request exceeds length limit")
        return self.stream.read(size)


def serve(config: dict, stdin, stdout) -> int:
    backend = None
    try:
        if not config.get("backend_factory"):
            raise ValueError("mono depth worker requires a deployment adapter")
        backend = build_backend(config)
        write_frame(stdout, encode_response(MonoDepthResponse("ready", diagnostics=backend.describe())))
        reader = _RequestReader(stdin)
        while (payload := read_frame(reader)) is not None:
            request = decode_request(payload)
            if request.image is None:
                break
            try:
                depth = backend.infer(request.image, request.intrinsics)
            except BackendRequestError as exc:
                result = MonoDepthResponse("invalid_request", error=str(exc)[:8192])
            else:
                if depth.shape != request.image.shape[:2]:
                    raise ProtocolError("mono depth must match the original image grid")
                result = MonoDepthResponse("ok", depth, backend.describe())
            write_frame(stdout, encode_response(result))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        try:
            write_frame(stdout, encode_response(MonoDepthResponse("error", error=f"{type(exc).__name__}: {exc}"[:8192])))
        except (OSError, ProtocolError):
            pass
        return 1
    finally:
        if backend is not None:
            backend.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("expected one deployment config JSON argument", file=sys.stderr)
        return 2
    try:
        config = json.loads(argv[0])
        if not isinstance(config, dict):
            raise ValueError("deployment config must be an object")
    except ValueError as exc:
        print(f"invalid deployment config: {exc}", file=sys.stderr)
        return 2
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as wire:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        return serve(config, sys.stdin.buffer, wire)


if __name__ == "__main__":
    raise SystemExit(main())
