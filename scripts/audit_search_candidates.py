#!/usr/bin/env python3
"""Audit whether RetroGraft-only route steps occur in search top-k proposals.

The search JSONL must contain one record per target with ``solved`` and an
``expansions`` list. Each expansion contains ``product`` and ``candidates``;
each candidate may be a dot-separated precursor string, a list of precursor
SMILES, or a mapping with ``reactants``/``precursors``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem, RDLogger

from retrograft.verifier import tree_to_steps

RDLogger.DisableLog("rdApp.*")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def canonical_reactants(values: Iterable[Any]) -> tuple[str, ...] | None:
    canonical = tuple(sorted(canonicalize(str(value)) for value in values))
    return canonical if canonical and all(canonical) else None


def candidate_reactants(value: Any) -> tuple[str, ...] | None:
    if isinstance(value, dict):
        value = value.get("reactants") or value.get("precursors") or []
    if isinstance(value, str):
        value = value.split(".")
    if not isinstance(value, (list, tuple)):
        return None
    return canonical_reactants(value)


def first_revision_event(row: dict[str, Any]) -> dict[str, Any] | None:
    for attempt in row.get("attempts", []):
        for event in attempt.get("trace") or []:
            if event.get("stage") == "revision" and event.get("iteration") == 1:
                return event
    return None


def initial_is_grounded_stock_incomplete(row: dict[str, Any]) -> bool:
    event = first_revision_event(row)
    if event is None:
        return False
    failures = event.get("route_failures") or []
    return bool(
        event.get("parsed")
        and not event.get("reaction_failure")
        and int(event.get("valid_steps", 0) or 0) == int(event.get("steps", 0) or 0)
        and int(event.get("nonstock_leaves", 0) or 0) > 0
        and failures
        and all(str(item).startswith("nonstock_leaf:") for item in failures)
    )


def expansion_index(row: dict[str, Any], top_k: int) -> dict[str, set[tuple[str, ...]]]:
    output: dict[str, set[tuple[str, ...]]] = {}
    for expansion in row.get("expansions") or []:
        if not isinstance(expansion, dict):
            continue
        product = canonicalize(str(expansion.get("product", "")))
        if not product:
            continue
        candidates = output.setdefault(product, set())
        for value in (expansion.get("candidates") or [])[:top_k]:
            reactants = candidate_reactants(value)
            if reactants:
                candidates.add(reactants)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrograft", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    retrograft = {
        canonicalize(str(row.get("target", ""))): row
        for row in read_jsonl(args.retrograft)
        if row.get("solved") and isinstance(row.get("final_tree"), dict)
    }
    search = {
        canonicalize(str(row.get("target", ""))): row
        for row in read_jsonl(args.search)
        if canonicalize(str(row.get("target", "")))
    }

    rows = []
    for target in sorted(set(retrograft) & set(search)):
        route_row = retrograft[target]
        search_row = search[target]
        if search_row.get("solved"):
            continue
        candidates = expansion_index(search_row, args.top_k)
        missing = []
        for product, reactants in tree_to_steps(route_row["final_tree"]):
            canonical_product = canonicalize(product)
            canonical_precursors = canonical_reactants(reactants)
            if (
                not canonical_product
                or canonical_precursors is None
                or canonical_precursors not in candidates.get(canonical_product, set())
            ):
                missing.append(
                    {
                        "product": canonical_product,
                        "reactants": list(canonical_precursors or ()),
                    }
                )
        rows.append(
            {
                "target": target,
                "initial_grounded_stock_incomplete": (
                    initial_is_grounded_stock_incomplete(route_row)
                ),
                "required_step_absent_from_top_k": bool(missing),
                "missing_steps": missing,
            }
        )

    report = {
        "top_k": args.top_k,
        "retrograft_only_targets": len(rows),
        "initial_grounded_stock_incomplete": sum(
            row["initial_grounded_stock_incomplete"] for row in rows
        ),
        "required_step_absent_from_top_k": sum(
            row["required_step_absent_from_top_k"] for row in rows
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
