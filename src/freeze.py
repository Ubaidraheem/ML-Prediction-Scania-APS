"""Freeze the Milestone 1 choice and artifacts before held-out evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .train import ARTIFACTS, DATA, ROOT


MANIFEST = ARTIFACTS / "frozen_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_files(metadata: dict) -> list[Path]:
    files = [DATA, ARTIFACTS / "metadata.json", ARTIFACTS / "split_indices.npz"]
    for model in metadata["models"].values():
        files.append(ARTIFACTS / model["artifact"])
        if "preprocessing_artifact" in model:
            files.append(ARTIFACTS / model["preprocessing_artifact"])
    return files


def verify_frozen() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        path = ROOT / relative
        # A published demo can ship frozen artifacts without redistributing the source CSV.
        if path == DATA and not path.exists():
            continue
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen file is missing or changed: {relative}")
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    if not metadata["complete"] or metadata["intended_demo_model"] != manifest["selected_model"]:
        raise ValueError("Frozen model choice changed")
    for name, threshold in manifest["thresholds"].items():
        if metadata["models"][name]["threshold"] != threshold:
            raise ValueError(f"Frozen threshold changed: {name}")
    return metadata


def main() -> None:
    if MANIFEST.exists():
        raise SystemExit(f"Freeze already exists: {MANIFEST}")
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    if not metadata["complete"] or len(metadata["models"]) != 3:
        raise SystemExit("A complete Milestone 1 run is required before freezing")
    files = expected_files(metadata)
    manifest = {
        "purpose": "Milestone 1 artifacts and model choice frozen before opening official test CSV",
        "selected_model": metadata["intended_demo_model"],
        "thresholds": {name: model["threshold"] for name, model in metadata["models"].items()},
        "sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in files},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_frozen()
    print(f"Frozen {len(files)} files; selected {manifest['selected_model']}")


if __name__ == "__main__":
    main()
