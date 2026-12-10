#!/usr/bin/env python3
"""Evaluate route steps with one or more held-out forward-model services."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from rdkit import Chem, RDLogger

from retrograft.verifier import tree_to_steps

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def parse_endpoint(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("endpoint must be NAME=URL")
    name, url = value.split("=", 1)
    if not name or not url:
        raise argparse.ArgumentTypeError("endpoint must be NAME=URL")
    return name, url


def load_routes(path: Path) -> dict[str, list[tuple[str, list[str]]]]:
    routes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("solved") or not isinstance(row.get("final_tree"), dict):
            continue
        routes[str(row["target"])] = tree_to_steps(row["final_tree"])
    return routes


def query(
    endpoint: str,
    reactants: str,
    top_n: int,
    timeout: float,
) -> list[str]:
    try:
        response = requests.post(
            endpoint,
            json={"smiles": reactants, "top_n": top_n},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []
    products = []
    for item in payload if isinstance(payload, list) else []:
        value = item.get("products") if isinstance(item, dict) else item
        if isinstance(value, list):
            candidates = value
        else:
            candidates = str(value or "").split(".")
        products.extend(
            canonical
            for canonical in (canonicalize(item) for item in candidates)
            if canonical
        )
    return products[:top_n]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument(
        "--endpoint",
        action="append",
        type=parse_endpoint,
        required=True,
        help="repeat NAME=URL for each held-out forward model",
    )
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    routes = load_routes(args.routes)
    reactant_sets = sorted(
        {
            ".".join(sorted(canonicalize(item) for item in reactants))
            for steps in routes.values()
            for _, reactants in steps
        }
    )
    predictions: dict[str, dict[str, list[str]]] = {}
    for name, endpoint in args.endpoint:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            values = executor.map(
                lambda reactants: query(
                    endpoint,
                    reactants,
                    args.top_n,
                    args.timeout,
                ),
                reactant_sets,
            )
        predictions[name] = dict(zip(reactant_sets, values))

    model_step_hits = {name: 0 for name, _ in args.endpoint}
    total_steps = 0
    union_step_hits = 0
    union_route_hits = 0
    per_route = {}
    for target, steps in routes.items():
        route_valid = bool(steps)
        flags = []
        for product, reactants in steps:
            total_steps += 1
            canonical_product = canonicalize(product)
            reactant_key = ".".join(sorted(canonicalize(item) for item in reactants))
            step_flags = {
                name: canonical_product in predictions[name].get(reactant_key, [])
                for name, _ in args.endpoint
            }
            for name, hit in step_flags.items():
                model_step_hits[name] += int(hit)
            union_hit = any(step_flags.values())
            union_step_hits += int(union_hit)
            route_valid = route_valid and union_hit
            flags.append(step_flags)
        union_route_hits += int(route_valid)
        per_route[target] = {"all_steps_union_valid": route_valid, "steps": flags}

    report = {
        "routes": len(routes),
        "steps": total_steps,
        "models": {
            name: {
                "step_hits": model_step_hits[name],
                "step_rate": (
                    100.0 * model_step_hits[name] / total_steps if total_steps else 0.0
                ),
            }
            for name, _ in args.endpoint
        },
        "union": {
            "step_hits": union_step_hits,
            "step_rate": 100.0 * union_step_hits / total_steps if total_steps else 0.0,
            "route_hits": union_route_hits,
            "route_rate": (100.0 * union_route_hits / len(routes) if routes else 0.0),
        },
        "per_route": per_route,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
