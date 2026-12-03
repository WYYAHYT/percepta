"""Download and verify assets for the six isolated monocular depth runtimes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("da3metric", "depth-anything-v2-metric", "depth-pro-2", "moge3", "optigeo", "yolo26-depth")


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _prepare_source(asset: dict) -> None:
    path = ROOT / asset["directory"]
    revision = asset["revision"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / "source"
            staged.mkdir()
            _git("init", "--quiet", cwd=staged)
            options = ("--filter=blob:none",) if asset.get("include") else ()
            _git("fetch", "--depth", "1", *options, asset["url"], revision, cwd=staged)
            if options:
                _git("sparse-checkout", "set", "--no-cone", *asset["include"], cwd=staged)
            _git("checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=staged)
            staged.rename(path)
    observed = _git("rev-parse", "HEAD", cwd=path)
    dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=path)
    if observed != revision or dirty:
        raise ValueError(f"Expected clean {path} at {revision}, observed {observed}: {dirty}")


def _verify(path: Path, checksum: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Asset hash mismatch: {path}")


def _prepare_file(asset: dict) -> None:
    path = ROOT / asset["path"]
    if path.exists():
        _verify(path, asset["sha256"])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with urlopen(asset["url"], timeout=120) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        _verify(staged, asset["sha256"])
        staged.rename(path)


def prepare(model: str) -> None:
    manifest = json.loads((ROOT / "uv_envs" / model / "assets.json").read_text())
    for source in manifest["sources"]:
        _prepare_source(source)
    for asset in manifest["files"]:
        _prepare_file(asset)
    print(f"Verified {manifest['model']} source and assets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="+", choices=MODELS)
    for selection in parser.parse_args().model:
        prepare(selection)
