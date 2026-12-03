"""Check one configured model with live weights through both the SDK and HTTP."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from percepta.client import PerceptaClient  # noqa: E402
from percepta.config import load_config  # noqa: E402
from percepta.masks import decode_depth, to_array  # noqa: E402
from percepta.schema import Calibration, DepthRef, PerceiveResponse  # noqa: E402
from scripts.da3_smoke import calibrated_scene  # noqa: E402
from scripts.foundation_stereo_smoke import live_client  # noqa: E402


def calibrated_images(count: int) -> tuple[dict, dict]:
    frames, intrinsics, poses = calibrated_scene()
    images = {f"cam{i}": frames[i] for i in range(count)}
    calibration = {
        camera: Calibration(
            camera=camera, width=image.shape[1], height=image.shape[0],
            K=intrinsics[i].tolist(), T_world_cam=poses[i].tolist(),
        )
        for i, (camera, image) in enumerate(images.items())
    }
    return images, calibration


def assert_agreement(
    local: PerceiveResponse, remote: PerceiveResponse, images: dict[str, np.ndarray],
) -> None:
    assert len(local.percepts) == len(remote.percepts)
    for first, second in zip(local.percepts, remote.percepts, strict=True):
        assert (first.camera, first.status) == (second.camera, second.status)
        assert first.provenance.model_sha256 == second.provenance.model_sha256
        assert len(first.observations) == len(second.observations)
        for a, b in zip(first.observations, second.observations, strict=True):
            np.testing.assert_allclose(a.score, b.score, atol=1e-4, rtol=1e-3)
            np.testing.assert_allclose(a.box_xyxy, b.box_xyxy, atol=0.5, rtol=0)
            assert (a.mask is None) == (b.mask is None)
            if a.mask is not None:
                shape = images[first.camera].shape[:2]
                np.testing.assert_array_equal(
                    to_array(a.mask, expected_size=shape), to_array(b.mask, expected_size=shape),
                )
            if "boxes3d" in first.extras:
                cuboid_a = first.extras["boxes3d"][a.object_id]
                cuboid_b = second.extras["boxes3d"][b.object_id]
                assert cuboid_a["frame"] == cuboid_b["frame"]
                corners_a = np.asarray(cuboid_a["corners_m"])
                corners_b = np.asarray(cuboid_b["corners_m"])
                assert corners_a.shape == corners_b.shape == (8, 3)
                assert np.isfinite(corners_a).all()
                np.testing.assert_allclose(corners_a, corners_b, atol=1e-4, rtol=1e-3)
                np.testing.assert_allclose(cuboid_a["centroid_m"], cuboid_b["centroid_m"],
                                           atol=1e-4, rtol=1e-3)
        if "depth" in first.extras:
            a_depth = DepthRef.model_validate(first.extras["depth"])
            b_depth = DepthRef.model_validate(second.extras["depth"])
            assert a_depth.shape == b_depth.shape == images[first.camera].shape[:2]
            a_map = decode_depth(a_depth.data, a_depth.shape)
            b_map = decode_depth(b_depth.data, b_depth.shape)
            assert np.isfinite(a_map).all() and np.any(a_map > 0)
            np.testing.assert_allclose(a_map, b_map, atol=1e-4, rtol=1e-3)
    assert bool(local.fused) == bool(remote.fused)
    if local.fused is not None:
        a, b = local.fused, remote.fused
        assert a.provenance.model_sha256 == b.provenance.model_sha256
        assert a.geometry is not None and b.geometry is not None
        for field in ("centroid", "bbox3d_min", "bbox3d_max", "top_z", "uncertainty_m"):
            first, second = getattr(a.geometry, field), getattr(b.geometry, field)
            if first is None or second is None:
                assert first is second, field
            else:
                np.testing.assert_allclose(first, second, atol=1e-4, rtol=1e-3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", type=Path, action="append")
    parser.add_argument("--prompt", default="scene")
    parser.add_argument("--point", nargs=2, type=int, metavar=("U", "V"))
    parser.add_argument("--context", type=json.loads, default={})
    args = parser.parse_args()
    config = load_config(args.config)
    config.warmup.enabled = False
    name = config.pipeline.default[0]
    views = {"stereo_3d": 2, "triview_3d": 3}.get(name, 1)
    images, calibration = calibrated_images(views)
    if args.image:
        if name in {"stereo_3d", "triview_3d"}:
            parser.error("geometry smoke uses the calibrated textured plane")
        images = {}
        for i, path in enumerate(args.image):
            with Image.open(path) as image:
                images[f"cam{i}"] = np.array(image.convert("RGB"))
        if name == "mono_depth":
            # Provide intrinsics for models that require a focal length; the photo's true
            # depth is unmeasured, so its geometry cannot be used to claim metric accuracy.
            calibration = {}
            for camera, image in images.items():
                h, w = image.shape[:2]
                focal = 0.85 * w
                calibration[camera] = Calibration(
                    camera=camera, width=w, height=h,
                    K=[[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]],
                    T_world_cam=np.eye(4).tolist(),
                )
        else:
            calibration = {}
    context = dict(args.context)
    if name == "mono_depth":
        context["return_depth"] = True
    if name == "stereo_3d":
        context.update(stereo_left="cam0", stereo_right="cam1")
    prompt = {"type": "point", "point": args.point} if args.point else args.prompt
    options = {"cache": False, "fuse": name in {"stereo_3d", "triview_3d"}, "min_score": 0.05}
    started = time.perf_counter()
    with PerceptaClient() as client:
        local = client.perceive_local(images, [prompt], calibration, context, options, config=config)
    local_elapsed = time.perf_counter() - started
    outcomes = local.percepts if local.fused is None else [*local.percepts, local.fused]
    assert any(p.status == "ok" for p in outcomes), [(p.status, p.message) for p in outcomes]
    assert any(p.provenance.model_sha256 for p in outcomes if p.status == "ok")
    with live_client(config) as (client, _app):
        remote = client.perceive(images, [prompt], calibration, context, options)
        assert_agreement(local, remote, images)
    print(json.dumps({
        "tool": name, "local_wall_s": round(local_elapsed, 3),
        "timings_ms": remote.timings_ms, "http_agrees": True,
        "results": [
            {"camera": p.camera, "status": p.status, "model": p.provenance.model,
             "sha256": p.provenance.model_sha256, "instances": len(p.observations),
             "median_depth_m": p.extras.get("median_depth_m"),
             "centroid_world_m": p.geometry.centroid if p.geometry else None}
            for p in outcomes
        ],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
