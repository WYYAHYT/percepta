"""CPU regression coverage for the new segmentation tools and worker framing."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from percepta.backends.base import BackendRequestError
from percepta.backends.segmentation_adapters import (
    GroundedSam2Adapter,
    Sam2Adapter,
    Yolo26SegAdapter,
)
from percepta.config import AppConfig
from percepta.masks import encode_image, to_array
from percepta.pipeline import PipelineRunner
from percepta.registry import ToolRegistry
from percepta.schema import PerceiveRequest, Prompt
from percepta.tools.sam_v import SamVTool
from percepta.tools.segmentation import GroundedSam2Tool, Sam2Tool, Yolo26SegTool, YoloE26Tool


class FakeSegmentationAdapter:
    """Return a mask of bright pixels and deliberately log to stdout."""

    def __init__(self, **_):
        print("worker startup log")

    def set_image(self, image, depth):
        if image.shape[0] == 1:
            raise BackendRequestError("rejected fixture image")
        self.image = image

    def segment(self, prompt):
        print("worker inference log")
        if prompt.text == "reject":
            raise BackendRequestError("rejected fixture prompt")
        return (self.image[:, :, 0] > 200)[None], None, np.asarray([0.75], dtype=np.float32)

    def close(self):
        pass


class FakeSamVAdapter:
    def __init__(self, **_):
        print("joint worker startup log")

    def segment_views(self, images, source, prompt):
        print("joint worker inference log")
        masks = [image[:, :, 0] > 200 for image in images]
        return masks, np.full(len(images), 0.8 if source == 0 else 0.6, dtype=np.float32)

    def close(self):
        pass


def _image(height, width):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[1:4, 2:6, 0] = 255
    return image


def _request(tool, images, prompt, context=None):
    return PerceiveRequest(
        images={name: encode_image(image) for name, image in images.items()},
        prompts=[prompt], options={"tools": [tool.name], "fuse": False},
        context=context or {},
    )


def _runner(tool, monkeypatch, tmp_path):
    checkpoint = tmp_path / "mock.pt"
    checkpoint.touch()
    tests_root = str(Path(__file__).resolve().parents[2])
    monkeypatch.setenv("PYTHONPATH", tests_root)
    registry = ToolRegistry(discover=False)
    registry.register(tool.name, tool)
    settings = {"python": sys.executable, "checkpoint": str(checkpoint), "timeout_s": 10}
    settings.update({asset: str(checkpoint) for asset in tool.assets})
    config = AppConfig(tools={tool.name: settings})
    return PipelineRunner(registry, config)


def test_registered_single_image_segmenters_advertise_their_prompts():
    for tool, prompts in (
        (YoloE26Tool, {"text"}), (Yolo26SegTool, {"text"}),
        (Sam2Tool, {"point", "box"}), (GroundedSam2Tool, {"text"}),
    ):
        entry = ToolRegistry().entry(tool.name)
        assert entry.factory is tool
        assert tool().capabilities().prompts == prompts


def test_single_image_worker_handles_logging_bad_prompt_and_original_pixels(monkeypatch, tmp_path):
    class FixtureTool(Yolo26SegTool):
        adapter = "tests.unit.test_segmentation_integration:FakeSegmentationAdapter"

    runner = _runner(FixtureTool, monkeypatch, tmp_path)
    images = {"first": _image(8, 12)}
    try:
        request = _request(FixtureTool, images, Prompt(type="text", text="reject"))
        assert runner.perceive(request).percepts[0].status == "invalid_request"
        request = _request(FixtureTool, images, Prompt(type="text", text="red"))
        result = runner.perceive(request).percepts[0]
        assert result.status == "ok"
        assert result.observations[0].box_xyxy == [2, 1, 6, 4]
        np.testing.assert_array_equal(to_array(result.observations[0].mask), images["first"][:, :, 0] > 200)
    finally:
        runner.close()


def test_bad_image_preparation_preserves_other_camera_results(monkeypatch, tmp_path):
    class FixtureTool(Yolo26SegTool):
        adapter = "tests.unit.test_segmentation_integration:FakeSegmentationAdapter"

    runner = _runner(FixtureTool, monkeypatch, tmp_path)
    images = {"first": _image(1, 12), "second": _image(8, 12)}
    try:
        request = _request(FixtureTool, images, Prompt(type="text", text="red"))
        first, second = runner.perceive(request).percepts
        assert (first.camera, first.status, first.message) == (
            "first", "invalid_request", "BackendRequestError: rejected fixture image",
        )
        assert first.extras["code"] == "invalid_request"
        assert (second.camera, second.status) == ("second", "ok")
        assert second.observations[0].box_xyxy == [2, 1, 6, 4]
    finally:
        runner.close()


def test_grounded_sam2_loads_the_configured_detector_file(monkeypatch, tmp_path):
    checkpoint = tmp_path / "custom.safetensors"
    detector_config = object()

    class Detector:
        @staticmethod
        def from_pretrained(path, *, config, local_files_only, use_safetensors):
            assert Path(path) == checkpoint
            assert config is detector_config and local_files_only and use_safetensors
            return Detector()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    def load_config(path, *, local_files_only):
        assert Path(path) == tmp_path and local_files_only
        return detector_config

    def load_processor(path, *, local_files_only):
        assert Path(path) == tmp_path and local_files_only
        return object()

    monkeypatch.setattr(Sam2Adapter, "__init__", lambda self: setattr(self, "device", "cpu"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=load_config),
        AutoProcessor=SimpleNamespace(from_pretrained=load_processor),
        AutoModelForZeroShotObjectDetection=Detector,
    ))
    adapter = GroundedSam2Adapter(detector_checkpoint=str(checkpoint))
    assert isinstance(adapter.detector, Detector)


def test_sam_v_preserves_view_shapes_and_source_camera_when_caching(monkeypatch, tmp_path):
    class FixtureTool(SamVTool):
        adapter = "tests.unit.test_segmentation_integration:FakeSamVAdapter"

    runner = _runner(FixtureTool, monkeypatch, tmp_path)
    images = {"alpha": _image(8, 12), "beta": _image(10, 9)}
    prompt = Prompt(type="point", point=[3, 2])
    try:
        invalid = runner.perceive(_request(FixtureTool, images, prompt))
        assert all(item.status == "invalid_request" for item in invalid.percepts)
        negative = runner.perceive(_request(
            FixtureTool, images, Prompt(type="point", point=[3, 2], label=False),
            {"sam_v_prompt_camera": "alpha"},
        ))
        assert all(item.status == "invalid_request" for item in negative.percepts)
        for source, score in (("alpha", 0.8), ("beta", 0.6)):
            result = runner.perceive(
                _request(FixtureTool, images, prompt, {"sam_v_prompt_camera": source}),
            )
            groups = {item.extras["instance_group_id"] for item in result.percepts}
            assert len(groups) == 1
            for item in result.percepts:
                assert item.status == "ok" and item.extras["prompt_camera"] == source
                assert item.observations[0].score == pytest.approx(score)
                np.testing.assert_array_equal(
                    to_array(item.observations[0].mask), images[item.camera][:, :, 0] > 200,
                )
    finally:
        runner.close()


def test_fixed_yolo_unknown_label_is_no_match_without_model_inference():
    adapter = object.__new__(Yolo26SegAdapter)
    adapter.model = type("Model", (), {"names": {0: "person"}})()
    adapter.set_image(_image(8, 12))
    masks, boxes, scores = adapter.segment(Prompt(type="text", text="never-trained object"))
    assert masks.shape == (0, 8, 12)
    assert boxes is None and scores.shape == (0,)
