"""Input and output helpers for benchmark runs."""

from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path
from typing import Any


def load_targets(path: str | Path) -> list[str]:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".txt", ".smi", ".smiles"}:
        output = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                value = ast.literal_eval(line)
            except (SyntaxError, ValueError):
                value = line
            if isinstance(value, (tuple, list)) and value:
                value = value[0]
            if isinstance(value, str) and value:
                output.append(value)
        return output

    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
    elif suffix == ".jsonl":
        payload = [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix in {".pkl", ".pickle"}:
        with source.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        raise ValueError(f"unsupported target format: {source}")

    if isinstance(payload, dict):
        return [str(value) for value in payload.keys()]
    if not isinstance(payload, list):
        raise ValueError(f"unsupported target payload: {type(payload)}")

    output = []
    for item in payload:
        if isinstance(item, str):
            output.append(item)
        elif isinstance(item, dict) and item.get("target"):
            output.append(str(item["target"]))
        elif isinstance(item, (tuple, list)) and item:
            first = item[0]
            if isinstance(first, str) and ">>" in first:
                first = first.split(">>", 1)[0]
            if isinstance(first, str):
                output.append(first)
    return output


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
