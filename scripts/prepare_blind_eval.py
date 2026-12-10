#!/usr/bin/env python3
"""Create source-blinded multi-route evaluation packets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from rdkit import Chem

from retrograft.verifier import tree_to_steps


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be LABEL=ROUTES_JSONL")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("source must be LABEL=ROUTES_JSONL")
    return label, Path(path)


def reactions_from_row(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("reaction_smiles"), list):
        return [str(item) for item in row["reaction_smiles"] if item]
    tree = row.get("final_tree") or row.get("route")
    if not isinstance(tree, dict):
        return []
    return [
        f"{product}>>{'.'.join(reactants)}"
        for product, reactants in tree_to_steps(tree)
    ]


def load_source(path: Path) -> dict[str, list[str]]:
    routes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        target = canonicalize(str(row.get("target", "")))
        reactions = reactions_from_row(row)
        if target and reactions:
            routes[target] = reactions
    return routes


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        type=parse_source,
        required=True,
        help="repeat LABEL=ROUTES_JSONL for each compared source",
    )
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--shards", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if len(args.source) < 2:
        parser.error("at least two route sources are required")

    sources = {label: load_source(path) for label, path in args.source}
    common = set.intersection(*(set(routes) for routes in sources.values()))
    targets = sorted(common)
    rng = random.Random(args.seed)
    rng.shuffle(targets)
    if args.limit is not None:
        targets = targets[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir = args.output_dir / "prompts"
    prompt_dir.mkdir(exist_ok=True)
    base_prompt = args.prompt.read_text(encoding="utf-8").rstrip()
    route_ids = [chr(ord("A") + index) for index in range(len(sources))]
    items = []
    keys = []

    for index, target in enumerate(targets, start=1):
        labels = list(sources)
        rng.shuffle(labels)
        item_id = (
            f"blind-route-{index:04d}-"
            f"{hashlib.sha256(target.encode()).hexdigest()[:10]}"
        )
        routes = []
        key_routes = []
        for route_id, label in zip(route_ids, labels):
            routes.append(
                {
                    "route_id": route_id,
                    "reaction_smiles": sources[label][target],
                }
            )
            key_routes.append(
                {
                    "route_id": route_id,
                    "source": label,
                    "n_steps": len(sources[label][target]),
                }
            )
        item = {
            "item_id": item_id,
            "target_smiles": target,
            "routes": routes,
        }
        items.append(item)
        keys.append({"item_id": item_id, "target_smiles": target, "routes": key_routes})
        (prompt_dir / f"{item_id}.txt").write_text(
            base_prompt + "\n\nInput:\n" + json.dumps(item, indent=2) + "\n",
            encoding="utf-8",
        )

    write_jsonl(args.output_dir / "blinded_items.jsonl", items)
    write_jsonl(args.output_dir / "answer_key.jsonl", keys)
    shard_count = max(1, min(args.shards, len(items) or 1))
    base_size, remainder = divmod(len(items), shard_count)
    shards = []
    offset = 0
    for shard_index in range(shard_count):
        size = base_size + int(shard_index < remainder)
        shard_items = [item["item_id"] for item in items[offset : offset + size]]
        shards.append({"shard": shard_index + 1, "item_ids": shard_items})
        offset += size
    (args.output_dir / "shard_manifest.json").write_text(
        json.dumps(shards, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "seed": args.seed,
        "sources": list(sources),
        "common_targets": len(common),
        "items": len(items),
        "shards": shard_count,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
