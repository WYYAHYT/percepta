"""Run the optional geometry models through the client and loopback service."""

import subprocess
import sys
from pathlib import Path

import pytest

from percepta.config import load_config

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    ("model", "tool"),
    [
        ("lite-any-stereo", "stereo_3d"),
        ("waft-stereo", "stereo_3d"),
        ("map-anything", "triview_3d"),
        ("vggt-omega", "triview_3d"),
    ],
)
def test_public_geometry_model_and_loopback_http(model, tool):
    if tool == "stereo_3d":
        pytest.importorskip("cv2")
    config_path = ROOT / "configs" / f"local-{model}.yaml"
    deployment = load_config(config_path).tool_config(tool)
    for setting in ("python", "source_dir", "checkpoint", "model_config", "encoder_source_dir"):
        if setting in deployment and not (ROOT / deployment[setting]).exists():
            pytest.skip(f"{model} requires local {setting}")
    subprocess.run(
        [sys.executable, "scripts/model_integration_smoke.py", "--config", str(config_path)],
        cwd=ROOT,
        check=True,
        timeout=180,
    )
