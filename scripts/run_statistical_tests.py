#!/usr/bin/env python3
"""Run paired success tests and the blinded-preference exact test."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def outcomes(path: Path) -> dict[str, bool]:
    return {str(row["target"]): bool(row.get("solved")) for row in read_jsonl(path)}


def binomial_upper_tail(successes: int, trials: int, probability: float) -> float:
    return sum(
        math.comb(trials, value)
        * probability**value
        * (1 - probability) ** (trials - value)
        for value in range(successes, trials + 1)
    )


def exact_mcnemar(ref_only: int, comparator_only: int) -> float:
    discordant = ref_only + comparator_only
    if not discordant:
        return 1.0
    lower = min(ref_only, comparator_only)
    tail = sum(math.comb(discordant, value) for value in range(lower + 1))
    return min(1.0, 2 * tail * 0.5**discordant)


def paired_success(reference: dict[str, bool], comparator: dict[str, bool]) -> dict:
    targets = sorted(set(reference) & set(comparator))
    ref_only = sum(reference[target] and not comparator[target] for target in targets)
    comparator_only = sum(
        comparator[target] and not reference[target] for target in targets
    )
    discordant = ref_only + comparator_only
    p_value = exact_mcnemar(ref_only, comparator_only)
    return {
        "matched_targets": len(targets),
        "reference_only": ref_only,
        "comparator_only": comparator_only,
        "paired_difference_percent": 100 * (ref_only - comparator_only) / len(targets),
        "mcnemar_exact_two_sided_p": p_value,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).parents[1] / "results",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # The D2 ablations and run2 use the same Hard190 target ordering and fixed
    # verifier.  The paired tests below assess target-level outcome changes;
    # the paper reports the three-run full-method mean separately.
    reference = outcomes(args.results / "main" / "hard190_run2.jsonl")
    tests = {}
    for name, filename in {
        "one_shot_rag": "one_shot.jsonl",
        "leaf_completion_only": "leaf_only.jsonl",
        "revision_only": "revision_only.jsonl",
        "no_retrieval": "no_retrieval.jsonl",
    }.items():
        tests[name] = paired_success(
            reference,
            outcomes(args.results / "ablations" / filename),
        )

    decisions = read_jsonl(args.results / "blind_eval" / "decisions.jsonl")
    decisive = [
        row
        for row in decisions
        if row["decoded_preference"] not in {"tie", "neither"}
    ]
    wins = sum(row["decoded_preference"] == "RetroGraft" for row in decisive)
    tests["blind_three_way"] = {
        "decisive": len(decisive),
        "RetroGraft_wins": wins,
        "chance_probability": 1 / 3,
        "one_sided_exact_binomial_p": binomial_upper_tail(
            wins, len(decisive), 1 / 3
        ),
    }

    rendered = json.dumps(tests, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
