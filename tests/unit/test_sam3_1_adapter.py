"""SAM 3.1 prompt translation, source-grid output and session isolation."""

import numpy as np
import pytest
from PIL import Image

from percepta.backends.base import BackendRequestError, BackendUnavailable
from percepta.backends.sam3_1_adapter import Sam31Adapter
from percepta.schema import Prompt


class PredictorFixture:
    def __init__(self):
        self.requests = []
        self.active_session = None
        self.state = None

    def _get_session(self, session_id):
        assert session_id == self.active_session
        return {"state": self.state}

    def handle_request(self, request):
        self.requests.append(request)
        request_type = request["type"]
        if request_type == "start_session":
            assert self.active_session is None
            self.active_session = str(len(self.requests))
            [image] = request["resource_path"]
            assert isinstance(image, Image.Image) and image.size == (12, 8)
            self.state = {"cached_frame_outputs": {}}
            return {"session_id": self.active_session}
        assert request["session_id"] == self.active_session
        if request_type == "close_session":
            self.active_session = None
            self.state = None
            return {"is_success": True}
        assert request_type == "add_prompt" and request["frame_index"] == 0
        # The pinned predictor merges point masks only into an existing frame cache.
        if "points" in request and 0 not in self.state["cached_frame_outputs"]:
            return {"frame_index": 0, "outputs": {
                "out_binary_masks": np.empty((0, 8, 12), dtype=bool),
                "out_probs": np.empty(0, dtype=np.float32),
            }}
        if request.get("text") == "fail":
            raise RuntimeError("model failure")
        shape = (1, 12, 8) if request.get("text") == "bad shape" else (1, 8, 12)
        scores = ["bad score"] if request.get("text") == "bad score" else [0.75]
        return {"frame_index": 0, "outputs": {
            "out_binary_masks": np.ones(shape, dtype=bool),
            "out_probs": np.array(scores),
        }}


@pytest.fixture
def adapter():
    adapter = Sam31Adapter.__new__(Sam31Adapter)
    adapter.predictor = PredictorFixture()
    adapter.set_image(np.zeros((8, 12, 3), dtype=np.uint8))
    return adapter


def test_prompts_use_independent_single_frame_sessions(adapter):
    prompts = [
        Prompt(type="text", text="bus"),
        Prompt(type="point", point=[3, 6]),
        Prompt(type="box", box=[0.125, 0.5, 0.5, 0.5], label=False),
    ]
    for prompt in prompts:
        masks, boxes, scores = adapter.segment(prompt)
        assert masks.shape == (1, 8, 12)
        assert boxes is None
        np.testing.assert_array_equal(scores, [0.75])

    requests = adapter.predictor.requests
    assert [request["type"] for request in requests] == [
        "start_session", "add_prompt", "close_session",
    ] * len(prompts)
    assert requests[1]["text"] == "bus"
    assert requests[4]["points"] == [[0.25, 0.75]]
    assert requests[4]["point_labels"] == [1]
    assert requests[4]["obj_id"] == 1
    assert requests[7]["bounding_boxes"] == [[0.0, 0.25, 0.375, 0.5]]
    assert requests[7]["bounding_box_labels"] == [0]


def test_rejected_point_does_not_start_a_session(adapter):
    with pytest.raises(BackendRequestError, match="inside its source image"):
        adapter.segment(Prompt(type="point", point=[12, 4]))
    assert adapter.predictor.requests == []


@pytest.mark.parametrize(("text", "error"), [
    ("fail", RuntimeError), ("bad shape", BackendUnavailable), ("bad score", BackendUnavailable),
])
def test_failed_prompt_closes_session(adapter, text, error):
    with pytest.raises(error):
        adapter.segment(Prompt(type="text", text=text))
    assert adapter.predictor.active_session is None
    assert adapter.segment(Prompt(type="text", text="bus"))[0].shape == (1, 8, 12)
