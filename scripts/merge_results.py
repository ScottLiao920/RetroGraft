#!/usr/bin/env python3
"""Merge result files by target, preferring successful later records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    order = []
    records: dict[str, dict[str, Any]] = {}
    for path in args.inputs:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            target = str(row.get("target", ""))
            if not target:
                continue
            if target not in records:
                order.append(target)
                records[target] = row
            elif row.get("solved") or not records[target].get("solved"):
                records[target] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(records[target], sort_keys=True) + "\n" for target in order),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
