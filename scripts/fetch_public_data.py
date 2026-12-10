#!/usr/bin/env python3
"""Download and verify the public benchmark snapshot used by the paper."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path(__file__).parents[1] / "data" / "sources.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.sources.read_text(encoding="utf-8"))
    upstream = manifest["upstream_repository"]
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.archive or args.output / "dataset.zip"

    if not archive.exists():
        request = urllib.request.Request(
            upstream["dataset_url"],
            headers={"User-Agent": "retrograft-reproducibility-artifact"},
        )
        with urllib.request.urlopen(request) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)

    observed = sha256(archive)
    expected = upstream["dataset_sha256"]
    if observed != expected:
        raise ValueError(
            f"dataset archive checksum mismatch: expected {expected}, got {observed}"
        )

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(args.output)

    dataset = args.output / "dataset"
    if not dataset.exists():
        candidates = [path for path in args.output.rglob("dataset") if path.is_dir()]
        if len(candidates) != 1:
            raise FileNotFoundError("could not locate extracted dataset directory")
        dataset = candidates[0]

    failures = []
    for name, record in manifest["files"].items():
        path = dataset / name
        if not path.exists():
            failures.append(f"missing {name}")
        elif sha256(path) != record["sha256"]:
            failures.append(f"checksum mismatch for {name}")
    if failures:
        raise ValueError("; ".join(failures))

    print(f"verified public snapshot at {dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
