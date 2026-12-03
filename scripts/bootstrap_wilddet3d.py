"""Fetch pinned WildDet3D source and seed its offline LingBot-Depth cache."""

from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from bootstrap_segmentation import ROOT, _checkout, _download, _sha256


def _checkout_archive(source: dict) -> None:
    path = ROOT / "models" / source["directory"]
    revision = source["revision"]
    marker = path / ".percepta-revision"
    if path.exists() and any(path.iterdir()):
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == revision:
            return
        raise ValueError(f"Expected WildDet3D dependency {path} at {revision}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        archive = Path(temporary) / "source.tar.gz"
        with urlopen(source["archive_url"], timeout=120) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        if _sha256(archive) != source["archive_sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {source['url']} at {revision}")
        staging = Path(temporary) / "staging"
        staging.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        extracted, = staging.iterdir()
        (extracted / marker.name).write_text(revision + "\n", encoding="utf-8")
        extracted.replace(path)


def prepare() -> None:
    manifest = json.loads((ROOT / "uv_envs/wilddet3d/assets.json").read_text())
    source, *submodules, support = manifest["sources"]
    _checkout(source)
    for module in submodules:
        _checkout_archive(module)
    _checkout(support)
    for asset in manifest["assets"]:
        _download(asset)

    # Upstream's config-only builder still resolves the LingBot-Depth repo's
    # model.pt from Hugging Face. Seed the locked revision as its offline main.
    lingbot = manifest["assets"][1]
    root = ROOT / "checkpoints/wilddet3d/hub" / f"models--{lingbot['repo_id'].replace('/', '--')}"
    revision = lingbot["revision"]
    model_path = root / "snapshots" / revision / lingbot["filename"]
    model_path.parent.mkdir(exist_ok=True, parents=True)
    target = ROOT / "checkpoints" / lingbot["path"]
    if model_path.is_symlink():
        if model_path.resolve() != target:
            raise ValueError(f"Unexpected LingBot-Depth cache link at {model_path}")
    else:
        model_path.symlink_to(Path("../../../..") / target.name)
    ref = root / "refs" / "main"
    ref.parent.mkdir(exist_ok=True, parents=True)
    ref.write_text(revision, encoding="utf-8")
    print("Verified WildDet3D source and assets.")


if __name__ == "__main__":
    prepare()
