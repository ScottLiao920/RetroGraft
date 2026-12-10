#!/usr/bin/env python3
"""Score one or more route sets with ChemCensor and compare shared targets."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

from retrograft.verifier import tree_to_steps

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be LABEL=RESULTS_JSONL")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("source must be LABEL=RESULTS_JSONL")
    return label, Path(path)


def load_routes(path: Path) -> dict[str, list[tuple[str, list[str]]]]:
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tree = row.get("final_tree")
        if not row.get("solved") or not isinstance(tree, dict):
            continue
        target = canonicalize(str(row.get("target", "")))
        if target:
            output[target] = tree_to_steps(tree)
    return output


def reaction_smiles(product: str, reactants: list[str]) -> str | None:
    canonical_product = canonicalize(product)
    canonical_reactants = sorted(canonicalize(item) for item in reactants)
    if not canonical_product or any(not item for item in canonical_reactants):
        return None
    return ".".join(canonical_reactants) + ">>" + canonical_product


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "fraction_at_least_3": sum(value >= 3 for value in values) / len(values),
        "score_5_count": sum(value == 5 for value in values),
        "score_5_rate": sum(value == 5 for value in values) / len(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        type=parse_source,
        required=True,
        help="repeat LABEL=RESULTS_JSONL for each planner",
    )
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    route_sets = {label: load_routes(path) for label, path in args.source}
    route_reactions: dict[str, dict[str, list[str | None]]] = {}
    unique = {}
    for label, routes in route_sets.items():
        route_reactions[label] = {}
        for target, steps in routes.items():
            reactions = [
                reaction_smiles(product, reactants) for product, reactants in steps
            ]
            route_reactions[label][target] = reactions
            for reaction in reactions:
                if reaction:
                    unique[reaction] = None

    from chemcensor.parallel import ParallelConfig, score_batch

    reaction_list = list(unique)
    scored = score_batch(
        reaction_list,
        db_path=str(args.database),
        config=ParallelConfig(n_workers=args.workers),
    )
    score_map = {
        reaction: result.with_functional_groups
        for reaction, result in zip(reaction_list, scored)
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_step_path = args.output_dir / "chemcensor_per_step.csv"
    route_means: dict[str, dict[str, float]] = {}
    step_scores: dict[str, list[float]] = {}
    with per_step_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "target", "step", "reaction", "score"])
        for label, routes in route_reactions.items():
            route_means[label] = {}
            step_scores[label] = []
            for target, reactions in routes.items():
                values = []
                for index, reaction in enumerate(reactions):
                    score = score_map.get(reaction) if reaction else None
                    writer.writerow([label, target, index, reaction or "", score])
                    if score is not None and score >= 0:
                        values.append(float(score))
                        step_scores[label].append(float(score))
                if values:
                    route_means[label][target] = statistics.mean(values)

    report: dict[str, Any] = {
        "sources": {
            label: {
                "routes": len(route_means[label]),
                "route_mean_scores": summarize(list(route_means[label].values())),
                "step_scores": summarize(step_scores[label]),
            }
            for label in route_means
        },
        "paired": {},
    }
    labels = list(route_means)
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            common = sorted(set(route_means[left]) & set(route_means[right]))
            left_values = [route_means[left][target] for target in common]
            right_values = [route_means[right][target] for target in common]
            left_higher = sum(
                left_value > right_value
                for left_value, right_value in zip(left_values, right_values)
            )
            right_higher = sum(
                right_value > left_value
                for left_value, right_value in zip(left_values, right_values)
            )
            ties = len(common) - left_higher - right_higher
            report["paired"][f"{left}_vs_{right}"] = {
                "shared_targets": len(common),
                f"{left}_mean": (statistics.mean(left_values) if left_values else None),
                f"{right}_mean": (
                    statistics.mean(right_values) if right_values else None
                ),
                f"{left}_higher": left_higher,
                f"{left}_higher_rate": left_higher / len(common) if common else None,
                f"{right}_higher": right_higher,
                f"{right}_higher_rate": right_higher / len(common) if common else None,
                "ties": ties,
            }

    (args.output_dir / "chemcensor_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
