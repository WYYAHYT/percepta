"""Prepare pinned assets for the optional stereo and multiview models."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from bootstrap_segmentation import _checkout, _download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("lite-any-stereo", "waft-stereo", "map-anything", "vggt-omega")


def _prepare_source(source: dict) -> None:
    parent = ROOT / "models"
    parent.mkdir(exist_ok=True)
    path = parent / source["directory"]
    if not path.exists():
        with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=parent) as temporary:
            checkout = Path(temporary) / "source"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            subprocess.run([
                "git", "-C", str(checkout), "fetch", "--depth", "1", source["url"], source["revision"],
            ], check=True)
            subprocess.run([
                "git", "-C", str(checkout), "checkout", "--quiet", "--detach", "FETCH_HEAD",
            ], check=True)
            checkout.rename(path)
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([
        "git", "-C", str(path), "status", "--porcelain", "--untracked-files=no",
    ], text=True)
    if revision != source["revision"] or dirty:
        raise ValueError(f"Expected clean {path} at {source['revision']}, observed {revision}: {dirty}")


def prepare(model: str) -> None:
    """Download and verify the assets required by one geometry config."""
    manifest = json.loads((ROOT / "uv_envs" / model / "assets.json").read_text())
    if "assets" in manifest:
        for source in manifest["sources"]:
            _checkout(source)
        for asset in manifest["assets"]:
            _download(asset)
        print(f"Verified {manifest['model']} source and assets.")
        return

    from huggingface_hub import hf_hub_download

    for source in manifest["sources"]:
        _prepare_source(source)

    weights = manifest["weights"]
    for asset in weights["files"]:
        filename = asset["filename"]
        path = ROOT / "checkpoints" / model / filename
        candidate = path
        if not path.exists():
            candidate = Path(hf_hub_download(
                repo_id=weights["repo_id"], revision=weights["revision"], filename=filename,
            ))
        with candidate.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"Asset hash mismatch: {candidate}")
        if candidate != path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
                staged = Path(stream.name)
                try:
                    with candidate.open("rb") as source_stream:
                        shutil.copyfileobj(source_stream, stream)
                    stream.close()
                    staged.replace(path)
                finally:
                    staged.unlink(missing_ok=True)
    print(f"Verified {manifest['model']} source and assets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    prepare(parser.parse_args().model)
