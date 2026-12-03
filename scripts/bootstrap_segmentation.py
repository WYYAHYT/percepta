"""Prepare pinned official assets for the optional segmentation runtimes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("yoloe-26", "yolo26-seg", "sam2", "grounded-sam2", "sam-v", "sam3-1")


def _checkout(source: dict) -> None:
    path = ROOT / "models" / source["directory"]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            checkout = Path(temporary) / "source"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            subprocess.run([
                "git", "-C", str(checkout), "-c", "http.version=HTTP/1.1",
                "fetch", "--depth", "1", source["url"], source["revision"],
            ], check=True)
            subprocess.run([
                "git", "-C", str(checkout), "checkout", "--quiet", "--detach", "FETCH_HEAD",
            ], check=True)
            checkout.rename(path)
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([
        "git", "-C", str(path), "status", "--porcelain", "--untracked-files=no",
        "--ignore-submodules=dirty",
    ], text=True)
    if revision != source["revision"] or dirty:
        raise ValueError(f"Expected clean {path} at {source['revision']}. Observed {revision}: {dirty}")
    modules = source["submodules"]
    if modules:
        subprocess.run([
            "git", "-C", str(path), "-c", "http.version=HTTP/1.1",
            "submodule", "update", "--init", "--depth", "1", "--", *modules,
        ], check=True)
        module_status = subprocess.check_output([
            "git", "-C", str(path), "status", "--porcelain", "--untracked-files=no",
        ], text=True)
        if module_status:
            raise ValueError(f"Modified tracked files in {path}: {module_status}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(asset: dict) -> None:
    path = ROOT / "checkpoints" / asset["path"]
    expected = asset["sha256"]
    if path.exists():
        if _sha256(path) != expected:
            raise ValueError(f"Existing asset has an unexpected SHA-256: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        with urllib.request.urlopen(asset["url"], timeout=60) as response, candidate.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        if _sha256(candidate) != expected:
            raise ValueError(f"Downloaded asset has an unexpected SHA-256: {path}")
        candidate.rename(path)


def prepare(model: str) -> None:
    """Download missing assets and verify each file against the manifest."""
    manifest = json.loads((ROOT / "uv_envs" / model / "assets.json").read_text())
    for source in manifest["sources"]:
        _checkout(source)
    for asset in manifest["assets"]:
        _download(asset)
    print(f"Verified {model} source and assets.")
    if gated := manifest.get("gated_checkpoint"):
        path = ROOT / "checkpoints" / gated["path"]
        if not path.is_file():
            print(f"Place the authorized {gated['repo_id']}/{gated['filename']} at {path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    prepare(parser.parse_args().model)
