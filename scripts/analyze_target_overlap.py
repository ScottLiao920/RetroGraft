#!/usr/bin/env python3
"""Compute matched-target outcome overlap between two planners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def load_outcomes(path: Path) -> dict[str, bool]:
    outcomes: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row: dict[str, Any] = json.loads(line)
        target = canonicalize(str(row.get("target", "")))
        if target:
            outcomes[target] = outcomes.get(target, False) or bool(row.get("solved"))
    return outcomes


def summarize(left: dict[str, bool], right: dict[str, bool]) -> dict[str, Any]:
    targets = sorted(set(left) & set(right))
    rows = [
        {"target": target, "left_solved": left[target], "right_solved": right[target]}
        for target in targets
    ]
    return {
        "matched_targets": len(targets),
        "both": sum(row["left_solved"] and row["right_solved"] for row in rows),
        "left_only": sum(
            row["left_solved"] and not row["right_solved"] for row in rows
        ),
        "right_only": sum(
            row["right_solved"] and not row["left_solved"] for row in rows
        ),
        "neither": sum(
            not row["left_solved"] and not row["right_solved"] for row in rows
        ),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-label", default="left")
    parser.add_argument("--right-label", default="right")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = summarize(load_outcomes(args.left), load_outcomes(args.right))
    report["left_label"] = args.left_label
    report["right_label"] = args.right_label
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
