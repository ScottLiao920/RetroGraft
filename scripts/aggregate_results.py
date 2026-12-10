#!/usr/bin/env python3
"""Summarize success, call usage, tokens, and run-to-run variation."""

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


def row_usages(row: dict[str, Any]) -> list[dict[str, Any]]:
    value = row.get("usage")
    if value is None:
        value = row.get("usages")
    return [item for item in (value or []) if isinstance(item, dict)]


def summarize_usage(
    rows: list[dict[str, Any]],
    *,
    input_price: float,
    output_price: float,
) -> dict[str, Any]:
    calls = [len(row_usages(row)) for row in rows]
    prompt = [
        sum(int(item.get("prompt_tokens", 0) or 0) for item in row_usages(row))
        for row in rows
    ]
    completion = [
        sum(int(item.get("completion_tokens", 0) or 0) for item in row_usages(row))
        for row in rows
    ]
    costs = [
        in_tokens * input_price / 1_000_000
        + out_tokens * output_price / 1_000_000
        for in_tokens, out_tokens in zip(prompt, completion)
    ]
    return {
        "targets": len(rows),
        "calls_median": statistics.median(calls) if calls else None,
        "calls_mean": statistics.mean(calls) if calls else None,
        "prompt_tokens_mean": statistics.mean(prompt) if prompt else None,
        "completion_tokens_mean": statistics.mean(completion) if completion else None,
        "tokens_mean": (
            statistics.mean(
                in_tokens + out_tokens
                for in_tokens, out_tokens in zip(prompt, completion)
            )
            if prompt
            else None
        ),
        "cost_mean": statistics.mean(costs) if costs else None,
    }


def summarize(
    path: Path,
    *,
    input_price: float,
    output_price: float,
) -> dict[str, Any]:
    rows = read_jsonl(path)
    solved = sum(bool(row.get("solved")) for row in rows)
    usages = [
        usage
        for row in rows
        for usage in row_usages(row)
        if isinstance(usage, dict)
    ]
    calls_by_target = [len(row.get("usage") or row.get("usages") or []) for row in rows]
    total_prompt = sum(int(item.get("prompt_tokens", 0) or 0) for item in usages)
    total_completion = sum(
        int(item.get("completion_tokens", 0) or 0) for item in usages
    )
    total_reasoning = sum(int(item.get("reasoning_tokens", 0) or 0) for item in usages)
    return {
        "path": str(path),
        "targets": len(rows),
        "solved": solved,
        "success_rate": 100.0 * solved / len(rows) if rows else 0.0,
        "calls": len(usages),
        "mean_calls_per_target": (
            statistics.mean(calls_by_target) if calls_by_target else 0.0
        ),
        "median_calls_per_target": (
            statistics.median(calls_by_target) if calls_by_target else 0.0
        ),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "reasoning_tokens": total_reasoning,
        "total_tokens": total_prompt + total_completion,
        "usage_all_targets": summarize_usage(
            rows,
            input_price=input_price,
            output_price=output_price,
        ),
        "usage_solved_targets": summarize_usage(
            [row for row in rows if row.get("solved")],
            input_price=input_price,
            output_price=output_price,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-price-per-million", type=float, default=0.15)
    parser.add_argument("--output-price-per-million", type=float, default=0.28)
    args = parser.parse_args()

    runs = [
        summarize(
            path,
            input_price=args.input_price_per_million,
            output_price=args.output_price_per_million,
        )
        for path in args.results
    ]
    success_rates = [run["success_rate"] for run in runs]
    report: dict[str, Any] = {"runs": runs}
    if success_rates:
        report["success_rate_mean"] = statistics.mean(success_rates)
        report["success_rate_sd"] = (
            statistics.stdev(success_rates) if len(success_rates) > 1 else 0.0
        )
    all_rows = [row for path in args.results for row in read_jsonl(path)]
    report["usage_all_target_runs"] = summarize_usage(
        all_rows,
        input_price=args.input_price_per_million,
        output_price=args.output_price_per_million,
    )
    report["usage_solved_target_runs"] = summarize_usage(
        [row for row in all_rows if row.get("solved")],
        input_price=args.input_price_per_million,
        output_price=args.output_price_per_million,
    )
    report["prices_per_million_tokens"] = {
        "input": args.input_price_per_million,
        "output": args.output_price_per_million,
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
