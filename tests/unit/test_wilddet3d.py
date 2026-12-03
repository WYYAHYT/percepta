"""CPU regression tests for calibrated WildDet3D results and worker frames."""

import numpy as np
import pytest

from percepta.backends.base import BackendRequestError, BackendUnavailable
from percepta.backends.stereo_protocol import ProtocolError
from percepta.backends.wilddet3d_adapter import _prompt_arguments
from percepta.backends.wilddet3d_protocol import (
    DETECTION_VALUES,
    WildDet3DRequest,
    WildDet3DResponse,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
)
from percepta.masks import encode_depth
from percepta.schema import Calibration, DepthRef, Prompt, ToolContext
from percepta.tools.wilddet3d import WildDet3DTool

IMAGE = np.zeros((4, 8, 3), np.uint8)
K = np.array([[8, 0, 4], [0, 8, 2], [0, 0, 1]], dtype=float)
CORNERS = np.array([[x, y, z] for x in [0, 1] for y in [1, 3] for z in [2, 5]])
TRANSFORM = np.array([[0, -1, 0, 3], [1, 0, 0, 2], [0, 0, 1, 4], [0, 0, 0, 1]])


def test_wilddet3d_transport_preserves_calibration_depth_and_empty_results():
    prompt = Prompt(type="point", point=[7, 3])
    depth = np.arange(32, dtype=np.float32).reshape(IMAGE.shape[:2])
    frame = decode_request(encode_request(WildDet3DRequest(IMAGE, prompt, K, depth)))
    np.testing.assert_array_equal(frame.image, IMAGE)
    np.testing.assert_array_equal(frame.intrinsics, K)
    np.testing.assert_array_equal(frame.depth, depth)
    assert frame.prompt == prompt
    with pytest.raises(ProtocolError, match="calibrated|intrinsics"):
        encode_request(WildDet3DRequest(IMAGE, prompt, depth=depth))
    raw = encode_response(WildDet3DResponse("ok", np.empty((0, DETECTION_VALUES), np.float32)))
    assert decode_response(raw).detections.shape == (0, DETECTION_VALUES)
    with pytest.raises(ProtocolError, match="byte length"):
        decode_response(raw + b"x")


def test_wilddet3d_converts_only_supported_geometric_prompts():
    request = WildDet3DRequest(IMAGE, Prompt(type="box", box=[0, 0.5, 0.75, 0.5]))
    assert _prompt_arguments(request) == {
        "input_boxes": [[0.0, 1.0, 3.0, 3.0]], "prompt_text": "geometric",
    }
    request.prompt = Prompt(type="point", point=[7, 3])
    assert _prompt_arguments(request)["input_points"] == [[(7, 3, 1)]]
    request.prompt = Prompt(type="point", point=[8, 3])
    with pytest.raises(BackendRequestError, match="outside"):
        _prompt_arguments(request)
    request.prompt = Prompt(type="point", point=[7, 3], label=False)
    with pytest.raises(BackendRequestError, match="positive"):
        _prompt_arguments(request)


def test_wilddet3d_world_cuboids_follow_top_k_and_object_id(monkeypatch):
    depth = np.full(IMAGE.shape[:2], 2.0, dtype=np.float32)
    calibration = Calibration(
        camera="with_calibration", width=8, height=4, K=K.tolist(),
        T_world_cam=TRANSFORM.tolist(), id="calibration-test",
        depth=DepthRef(shape=depth.shape, data=encode_depth(depth)),
    )
    ctx = ToolContext(
        request_id="wild-test", images={"with_calibration": IMAGE, "camera_only": IMAGE},
        calibration={"with_calibration": calibration},
    )
    calls = []

    class Stub:
        def infer(self, request):
            calls.append(request)
            return np.array([
                [0, 0, 2, 2, 0.30, *CORNERS.ravel()],
                [1, 2, 8, 4, 0.95, *CORNERS.ravel()],
            ])

    tool = WildDet3DTool()
    monkeypatch.setattr(tool, "_backend", Stub())
    world, camera = tool.perceive(ctx, [Prompt(type="text", text="shoe", top_k=1, min_score=0.5)])
    assert world.status == camera.status == "ok"
    assert world.provenance.calibration_id == "calibration-test"
    assert world.extras["intrinsics_source"] == "calibrated"
    assert world.extras["depth_source"] == "calibrated"
    assert camera.extras["intrinsics_source"] == "assumed"
    assert camera.extras["depth_source"] == "monocular"
    np.testing.assert_array_equal(calls[0].intrinsics, K)
    np.testing.assert_array_equal(calls[0].depth, depth)
    assert calls[1].intrinsics is None and calls[1].depth is None
    for result, frame, corners in [
        (world, "world", CORNERS @ TRANSFORM[:3, :3].T + TRANSFORM[:3, 3]),
        (camera, "camera", CORNERS),
    ]:
        observation, = result.observations
        assert observation.box_xyxy == [1, 2, 8, 4]
        assert observation.mask is None
        assert list(result.extras["boxes3d"]) == [observation.object_id]
        cuboid = result.extras["boxes3d"][observation.object_id]
        assert cuboid["frame"] == frame
        np.testing.assert_array_equal(cuboid["corners_m"], corners)
        np.testing.assert_array_equal(cuboid["centroid_m"], corners.mean(axis=0))
        assert result.geometry is None
        result.model_dump_json()


@pytest.mark.parametrize("failure, status", [
    (None, "not_found"), (BackendRequestError("bad prompt"), "invalid_request"),
    (BackendUnavailable("worker exited"), "unavailable"),
])
def test_wilddet3d_error_and_empty_status_are_distinct(monkeypatch, failure, status):
    class Stub:
        def infer(self, request):
            if failure is not None:
                raise failure
            return np.empty((0, DETECTION_VALUES))

    tool = WildDet3DTool()
    monkeypatch.setattr(tool, "_backend", Stub())
    ctx = ToolContext(request_id="wild-test", images={"cam": IMAGE})
    result, = tool.perceive(ctx, [Prompt(type="text", text="shoe")])
    assert result.status == status
    assert result.message == (str(failure) if failure is not None else None)
    assert not result.observations
