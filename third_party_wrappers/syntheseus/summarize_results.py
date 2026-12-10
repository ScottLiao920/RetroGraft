#!/usr/bin/env python
"""Rebuild results_summary.csv from results_partial.jsonl."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

def finite_float(value):
    if value in (None, "", "inf", "Infinity", "nan", "NaN"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: dict[tuple[str, str, str, str, str], list[dict]] = {}
    for row in rows:
        key = (
            row.get("run_id", ""),
            row.get("dataset", ""),
            row.get("algorithm", ""),
            row.get("model", ""),
            row.get("stock_path", ""),
        )
        grouped.setdefault(key, []).append(row)

    out_rows = []
    for key, group in sorted(grouped.items()):
        solved = sum(bool(r.get("solved")) for r in group)
        calls = [finite_float(r.get("reaction_model_calls")) for r in group]
        calls = [x for x in calls if x is not None]
        first_solution = [finite_float(r.get("first_solution_time")) for r in group]
        first_solution = [x for x in first_solution if x is not None]
        failures = sum(1 for r in group if r.get("error"))
        n = len(group)
        out_rows.append(
            {
                "run_id": key[0],
                "dataset": key[1],
                "algorithm": key[2],
                "model": key[3],
                "stock_path": key[4],
                "n_targets": n,
                "solved_count": solved,
                "success_rate": solved / n if n else 0.0,
                "avg_reaction_model_calls": sum(calls) / len(calls) if calls else "",
                "avg_first_solution_time": sum(first_solution) / len(first_solution) if first_solution else "",
                "failures": failures,
            }
        )

    fields = [
        "run_id",
        "dataset",
        "algorithm",
        "model",
        "stock_path",
        "n_targets",
        "solved_count",
        "success_rate",
        "avg_reaction_model_calls",
        "avg_first_solution_time",
        "failures",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {args.output} from {len(rows)} jsonl rows")


if __name__ == "__main__":
    main()
