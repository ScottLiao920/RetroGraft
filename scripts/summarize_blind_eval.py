#!/usr/bin/env python3
"""Decode blinded judge outputs and summarize decisive preferences."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_outputs(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return (
            read_jsonl(path)
            if path.suffix == ".jsonl"
            else [json.loads(path.read_text(encoding="utf-8"))]
        )
    output = []
    for candidate in sorted(path.rglob("*.json")):
        output.append(json.loads(candidate.read_text(encoding="utf-8")))
    return output


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [center - radius, center + radius]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-key", type=Path, required=True)
    parser.add_argument("--items", type=Path)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--focus", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    items_path = args.items or args.answer_key.with_name("blinded_items.jsonl")
    item_step_counts = {}
    if items_path.exists():
        for item in read_jsonl(items_path):
            item_id = str(item.get("item_id", ""))
            for route in item.get("routes", []):
                reactions = route.get("reaction_smiles") or []
                if item_id and isinstance(reactions, list):
                    item_step_counts[(item_id, str(route.get("route_id", "")))] = len(
                        reactions
                    )

    answer_key = {}
    step_counts = defaultdict(list)
    source_names = set()
    for row in read_jsonl(args.answer_key):
        item_id = str(row["item_id"])
        mapping = {
            str(route["route_id"]): str(route["source"])
            for route in row.get("routes", [])
        }
        answer_key[item_id] = mapping
        source_names.update(mapping.values())
        for route in row.get("routes", []):
            source = str(route.get("source", ""))
            n_steps = route.get("n_steps")
            if n_steps is None and isinstance(route.get("metadata"), dict):
                n_steps = route["metadata"].get("n_steps")
            if n_steps is None:
                n_steps = item_step_counts.get((item_id, str(route.get("route_id", ""))))
            if source and isinstance(n_steps, (int, float)):
                step_counts[source].append(int(n_steps))

    votes = Counter()
    flags = defaultdict(int)
    flags_per_route = defaultdict(list)
    evaluated = set()
    for output in load_outputs(args.outputs):
        item_id = str(output.get("item_id", ""))
        if item_id not in answer_key:
            continue
        preference = str(output.get("preference", ""))
        if preference in {"tie", "neither"}:
            winner = preference
        else:
            winner = answer_key[item_id].get(preference, "invalid")
        votes[winner] += 1
        evaluated.add(item_id)
        for route in output.get("route_evaluations", []):
            source = answer_key[item_id].get(str(route.get("route_id", "")))
            if source:
                count = len(route.get("major_incompatibilities") or [])
                flags[source] += count
                flags_per_route[source].append(count)

    decisive = sum(votes[source] for source in source_names)
    focus_wins = votes[args.focus]
    interval = wilson(focus_wins, decisive)
    report: dict[str, Any] = {
        "evaluated_items": len(evaluated),
        "votes": dict(votes),
        "decisive": decisive,
        "focus": args.focus,
        "focus_wins": focus_wins,
        "focus_rate": focus_wins / decisive if decisive else 0.0,
        "focus_rate_wilson_95": interval,
        "major_incompatibility_flags": dict(flags),
        "route_diagnostics": {
            source: {
                "routes_with_step_counts": len(step_counts[source]),
                "steps_mean": (
                    statistics.mean(step_counts[source])
                    if step_counts[source]
                    else None
                ),
                "steps_median": (
                    statistics.median(step_counts[source])
                    if step_counts[source]
                    else None
                ),
                "routes_with_evaluator_flags": len(flags_per_route[source]),
                "flags_mean": (
                    statistics.mean(flags_per_route[source])
                    if flags_per_route[source]
                    else None
                ),
                "no_flag_rate": (
                    sum(value == 0 for value in flags_per_route[source])
                    / len(flags_per_route[source])
                    if flags_per_route[source]
                    else None
                ),
            }
            for source in sorted(source_names)
        },
    }
    try:
        from scipy.stats import binomtest

        report["one_sided_binomial_p"] = float(
            binomtest(
                focus_wins,
                decisive,
                p=1 / max(len(source_names), 1),
                alternative="greater",
            ).pvalue
        )
    except ImportError:
        report["one_sided_binomial_p"] = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
