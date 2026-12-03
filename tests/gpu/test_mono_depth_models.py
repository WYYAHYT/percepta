"""Exercise each configured monocular model through the SDK and HTTP service."""

import subprocess
import sys
from pathlib import Path

import pytest

from percepta.config import load_config

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("model", [
    "yolo26-depth", "da3metric", "depth-anything-v2-metric", "moge3", "optigeo", "depth-pro-2",
])
def test_mono_depth_model_and_loopback_http(model):
    config_path = ROOT / "configs" / f"local-{model}.yaml"
    deployment = load_config(config_path).tool_config("mono_depth")
    required = [deployment[key] for key in ("python", "checkpoint", "model_config", "source_dir")
                if key in deployment]
    required.extend(deployment.get("support_source_dirs", ()))
    for path in required:
        if not (ROOT / path).exists():
            pytest.skip(f"{model} requires local asset {path}")
    subprocess.run(
        [sys.executable, "scripts/model_integration_smoke.py", "--config", str(config_path)],
        cwd=ROOT, check=True, timeout=180,
    )
