#!/usr/bin/env python3
"""Summarize route size, depth, and verifier-state flow across runs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def route_shape(tree: dict[str, Any] | None) -> tuple[int, int]:
    if not isinstance(tree, dict):
        return (0, 0)
    children = tree.get("children") or []
    if not isinstance(children, list) or not children:
        return (0, 0)
    child_shapes = [route_shape(child) for child in children if isinstance(child, dict)]
    return (
        1 + sum(steps for steps, _ in child_shapes),
        1 + max((depth for _, depth in child_shapes), default=0),
    )


def flatten_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for event in trace:
        output.append(event)
        subtrace = event.get("subtrace")
        if isinstance(subtrace, list):
            output.extend(flatten_trace(subtrace))
    return output


def top_level_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return top-level events without mixing in recursively generated subroutes."""

    output = []
    for attempt in row.get("attempts", []):
        trace = attempt.get("trace") or []
        output.extend(event for event in trace if isinstance(event, dict))
    return output


def stage_flow(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Reproduce the target-run accounting in the repair-scale transition table."""

    counts = {
        "target_runs": len(rows),
        "grounded_stock_incomplete": 0,
        "resolved_by_route_revision": 0,
        "not_gate_eligible_at_budget_end": 0,
        "persisted_to_leaf_gate": 0,
        "recovered_by_verified_graft": 0,
    }
    for row in rows:
        events = top_level_events(row)
        grounded = any(
            event.get("stage") == "revision"
            and event.get("parsed")
            and not event.get("reaction_failure")
            and int(event.get("nonstock_leaves", 0) or 0) > 0
            and not event.get("accepted")
            for event in events
        )
        if not grounded:
            continue
        counts["grounded_stock_incomplete"] += 1

        resolved = any(
            event.get("stage") == "revision" and event.get("accepted")
            for event in events
        )
        entered_leaf = any(
            event.get("stage") == "leaf_gate" and event.get("entered")
            for event in events
        )
        recovered = entered_leaf and any(
            event.get("stage") == "final_verification" and event.get("accepted")
            for event in events
        )
        if resolved:
            counts["resolved_by_route_revision"] += 1
        elif entered_leaf:
            counts["persisted_to_leaf_gate"] += 1
            counts["recovered_by_verified_graft"] += int(recovered)
        else:
            counts["not_gate_eligible_at_budget_end"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs = [read_jsonl(path) for path in args.results]
    rows = [row for run in runs for row in run]
    solved = [row for row in rows if row.get("solved")]
    shapes = [route_shape(row.get("final_tree")) for row in solved]
    leaf_gate_reached = 0
    verified_grafts = 0
    history_resets = 0
    exact_match_steps = 0
    fallback_match_steps = 0
    for row in rows:
        for attempt in row.get("attempts", []):
            events = flatten_trace(attempt.get("trace") or [])
            leaf_gate_reached += int(
                any(
                    event.get("stage") == "leaf_gate" and event.get("entered")
                    for event in events
                )
            )
            verified_grafts += sum(
                event.get("stage") == "leaf_completion" and event.get("grafted")
                for event in events
            )
            history_resets += sum(
                event.get("stage") == "history_reset" for event in events
            )
            for event in events:
                if event.get("stage") == "revision":
                    exact_match_steps += int(event.get("exact_match_steps", 0) or 0)
                    fallback_match_steps += int(
                        event.get("fallback_match_steps", 0) or 0
                    )

    steps = [shape[0] for shape in shapes]
    depths = [shape[1] for shape in shapes]
    report = {
        "runs": len(runs),
        "targets": len(rows),
        "solved": len(solved),
        "route_steps": {
            "mean": statistics.mean(steps) if steps else None,
            "median": statistics.median(steps) if steps else None,
        },
        "route_depth": {
            "mean": statistics.mean(depths) if depths else None,
            "median": statistics.median(depths) if depths else None,
        },
        "leaf_gate_attempts": leaf_gate_reached,
        "verified_grafts": verified_grafts,
        "history_resets": history_resets,
        "reaction_match_modes": {
            "exact": exact_match_steps,
            "fallback": fallback_match_steps,
        },
        "stage_flow": stage_flow(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
