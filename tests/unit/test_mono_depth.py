"""CPU coverage of mono worker framing, retries and shared depth output."""

import sys

import numpy as np
import pytest

from percepta.backends.base import BackendRequestError
from percepta.backends.mono_depth_backend import MonoDepthBackend
from percepta.backends.mono_depth_protocol import (
    MonoDepthResponse,
    decode_response,
    encode_response,
)
from percepta.backends.stereo_protocol import ProtocolError
from percepta.masks import decode_depth, encode_depth
from percepta.schema import Calibration, DepthRef, ToolContext
from percepta.tools.mono_depth import MonoDepthTool


class MonoAdapterFixture:
    def infer(self, image, intrinsics):
        if intrinsics is None:
            raise BackendRequestError("requires calibration")
        return image[:, :, 0].astype(np.float32) / 10

    def describe(self):
        return {"model": "fixture"}

    def close(self):
        pass


def test_worker_returns_metric_depth_and_survives_missing_intrinsics(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    worker = MonoDepthBackend(
        python=sys.executable, backend_factory=f"{__name__}:MonoAdapterFixture",
        startup_timeout_s=10, timeout_s=5,
    )
    image = np.full((7, 9, 3), 25, np.uint8)
    try:
        worker.start()
        pid = worker.describe()["pid"]
        with pytest.raises(BackendRequestError, match="requires calibration"):
            worker.infer(image, None)
        np.testing.assert_array_equal(worker.infer(image[:, ::-1], np.eye(3)), 2.5)
        assert worker.describe()["pid"] == pid
    finally:
        worker.close()
    assert not worker.describe()["running"]


def test_worker_protocol_rejects_invalid_depth_or_extra_bytes():
    for value in (np.nan, -1, np.inf):
        with pytest.raises(ProtocolError):
            encode_response(MonoDepthResponse("ok", np.full((7, 9), value, np.float32)))
    packet = encode_response(MonoDepthResponse("ok", np.ones((7, 9), np.float32)))
    for malformed in (packet[:-1], packet + b"X"):
        with pytest.raises(ProtocolError):
            decode_response(malformed)


def test_supplied_depth_precedes_estimates_and_wire_depth_is_opt_in():
    estimated = np.full((7, 9, 3), 25, np.uint8)
    provided = estimated.copy()
    tool = MonoDepthTool()
    tool._backend = MonoAdapterFixture()
    ref = DepthRef(shape=(7, 9), data=encode_depth(np.ones((7, 9), np.float32)))
    calibration = {
        camera: Calibration(camera=camera, width=9, height=7, K=np.eye(3).tolist(),
                            T_world_cam=np.eye(4).tolist(), depth=input_depth)
        for camera, input_depth in (("estimated", None), ("provided", ref))
    }
    kwargs = {"request_id": "mono", "images": {"estimated": estimated, "provided": provided},
              "calibration": calibration}
    ctx = ToolContext(**kwargs)
    [percept] = tool.perceive(ctx, [])
    assert percept.camera == "estimated" and percept.status == "ok"
    assert percept.extras == {"depth_unit": "m", "valid_fraction": 1.0, "median_depth_m": 2.5}
    assert list(ctx.extras["depth_by_camera"]) == ["estimated"]
    [reported] = tool.perceive(ToolContext(**kwargs, context={"return_depth": True}), [])
    output = reported.extras["depth"]
    np.testing.assert_array_equal(decode_depth(output["data"], output["shape"]), 2.5)
