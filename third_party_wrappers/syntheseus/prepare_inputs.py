#!/usr/bin/env python3
"""Convert prepared public RetroGraft inputs to Syntheseus text manifests."""

from __future__ import annotations

import argparse
import ast
import pickle
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else ""


def parse_target(line: str) -> str:
    line = line.strip()
    if not line:
        return ""
    if line.startswith("("):
        value = ast.literal_eval(line)
        line = value[0] if isinstance(value, tuple) else str(value)
    return canonicalize(line.split()[0])


def write_targets(source: Path, output: Path) -> None:
    rows = [parse_target(line) for line in source.read_text().splitlines()]
    rows = [row for row in rows if row]
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{output}: {len(rows)} targets")


def inventory_smiles(obj: Any) -> set[str]:
    """Extract SMILES from the pinned public Syntheseus inventory snapshot."""
    molecules = getattr(obj, "_mol_set", None)
    if molecules is None and isinstance(obj, (set, list, tuple)):
        molecules = obj
    if molecules is None:
        raise TypeError("unsupported inventory pickle; expected _mol_set or a sequence")
    rows = set()
    for molecule in molecules:
        smiles = getattr(molecule, "smiles", molecule)
        value = canonicalize(str(smiles))
        if value:
            rows.add(value)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepared-data",
        type=Path,
        required=True,
        help="Output directory produced by scripts/prepare_public_data.py.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    target_dir = args.output / "targets"
    stock_dir = args.output / "stocks"
    target_dir.mkdir(parents=True, exist_ok=True)
    stock_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = {
        "Hard190.smi": "hard190.txt",
        "Easy200.smi": "easy200.txt",
        "Pistachio-hard.smi": "pistachio_hard.txt",
        "Pistachio-reach.smi": "pistachio_reach.txt",
    }
    for output_name, source_name in benchmarks.items():
        write_targets(
            args.prepared_data / "benchmarks" / source_name,
            target_dir / output_name,
        )

    inventory_path = args.prepared_data / "stock" / "inventory.pkl"
    with inventory_path.open("rb") as handle:
        inventory = pickle.load(handle)
    stock = sorted(inventory_smiles(inventory))
    stock_path = stock_dir / "building_blocks.smi"
    stock_path.write_text("\n".join(stock) + "\n", encoding="utf-8")
    print(f"{stock_path}: {len(stock)} building blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
