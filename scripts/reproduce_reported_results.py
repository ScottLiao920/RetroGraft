#!/usr/bin/env python3
"""Recompute headline aggregates and consistency checks from compact evidence."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def close(observed: float, reported: float, tolerance: float = 0.11) -> None:
    if not math.isclose(observed, reported, abs_tol=tolerance):
        raise AssertionError(f"reported {reported}, recomputed {observed}")


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).parents[1] / "results" / "reported_results.json",
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=Path(__file__).parents[1] / "results",
    )
    args = parser.parse_args()
    report = json.loads(args.results.read_text(encoding="utf-8"))

    output = {}
    file_stems = {
        "Easy200": "easy200",
        "Hard190": "hard190",
        "Pistachio-reach": "pistachio_reach",
        "Pistachio-hard": "pistachio_hard",
    }
    for benchmark, row in report["main_success"].items():
        rates = [100 * solved / row["targets_per_run"] for solved in row["run_solved"]]
        mean = statistics.mean(rates)
        sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
        close(mean, row["mean_percent"])
        close(sd, row["sd_percent"])
        observed_solved = []
        for run in range(1, 4):
            evidence = read_jsonl(
                args.evidence_root
                / "main"
                / f"{file_stems[benchmark]}_run{run}.jsonl"
            )
            if len(evidence) != row["targets_per_run"]:
                raise AssertionError(f"unexpected evidence size for {benchmark} run {run}")
            observed_solved.append(sum(bool(item.get("solved")) for item in evidence))
        if observed_solved != row["run_solved"]:
            raise AssertionError(
                f"run counts disagree for {benchmark}: {observed_solved}"
            )
        output[benchmark] = {"run_percent": rates, "mean": mean, "sample_sd": sd}

    ablation_files = {
        "one_shot_rag": "one_shot.jsonl",
        "leaf_completion_only": "leaf_only.jsonl",
        "revision_only": "revision_only.jsonl",
        "no_retrieval": "no_retrieval.jsonl",
    }
    for name, filename in ablation_files.items():
        evidence = read_jsonl(args.evidence_root / "ablations" / filename)
        observed = 100 * sum(bool(item.get("solved")) for item in evidence) / len(evidence)
        close(observed, report["hard190_ablation_percent"][name])

    generator_files = {
        "gpt-5.4": "gpt_5_4.jsonl",
        "gpt-5.4-mini": "gpt_5_4_mini.jsonl",
        "gpt-5.5": "gpt_5_5.jsonl",
    }
    for name, filename in generator_files.items():
        evidence = read_jsonl(args.evidence_root / "generators" / filename)
        observed = 100 * sum(bool(item.get("solved")) for item in evidence) / len(evidence)
        close(observed, report["hard190_sensitivity_percent"]["generator"][name])

    blind = report["hard190_blind_evaluation"]
    decisive = blind["RetroGraft"] + blind["literature"] + blind["RetroStar-template-MLP"]
    close(100 * blind["RetroGraft"] / decisive, blind["decisive_RetroGraft_percent"])
    decisions = read_jsonl(args.evidence_root / "blind_eval" / "decisions.jsonl")
    observed_votes = Counter(item["decoded_preference"] for item in decisions)
    expected_votes = {
        "RetroGraft": blind["RetroGraft"],
        "Ground truth": blind["literature"],
        "Syntheseus retro_star/retrostar-template-mlp": blind["RetroStar-template-MLP"],
        "tie": blind["tie"],
        "neither": blind["neither"],
    }
    if dict(observed_votes) != expected_votes:
        raise AssertionError(f"blind decisions disagree: {dict(observed_votes)}")

    chem = report["hard190_chemcensor"]
    close(
        100 * chem["RetroGraft_higher_than_lsp_style"] / chem["lsp_style_shared"],
        81.6,
    )

    stage = report["hard190_stage_flow"]
    if (
        stage["resolved_by_revision"]
        + stage["not_gate_eligible_at_budget_end"]
        + stage["persisted_to_leaf_gate"]
        != stage["grounded_stock_incomplete"]
    ):
        raise AssertionError("stage-flow partition does not sum to its parent")

    match_pct = report["verifier_direct_match_percent"]
    close(match_pct["exact_template"] + match_pct["top100_fallback"], 100.0, tolerance=0.05)

    controlled = report["hard190_controlled_2m_cap"]
    for planner_name in ("RetroGraft", "AOT*", "LLM-Syn-Planner"):
        if planner_name not in controlled:
            raise AssertionError(f"missing controlled 2M-cap entry: {planner_name}")

    equal_tok = report["hard190_equal_token_controls"]
    if set(equal_tok["end_to_end_sr_percent"]) != {"50k", "100k", "250k"}:
        raise AssertionError("unexpected end-to-end token cap keys")
    if set(equal_tok["post_revision_rescue_percent"]) != {"25k", "50k", "100k"}:
        raise AssertionError("unexpected post-revision extra token cap keys")

    output["hard190_controlled_2m_cap"] = controlled
    print(json.dumps(output, indent=2))
    print("all reported-result consistency checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
