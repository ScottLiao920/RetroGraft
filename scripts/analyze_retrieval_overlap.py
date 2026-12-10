#!/usr/bin/env python3
"""Audit target-level similarity and four-level route overlap against the demonstration corpus."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from retrograft.io import load_targets

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def murcko_scaffold(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES, or empty string for acyclic/invalid."""
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None:
            return ""
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        if scaffold.GetNumAtoms() == 0:
            return ""
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return ""


def route_edges_and_intermediates(
    tree: dict[str, Any],
) -> tuple[list[tuple[str, frozenset[str]]], list[str]]:
    """Extract canonical (product, frozenset(reactants)) steps and internal intermediates."""
    if not isinstance(tree, dict):
        return [], []
    edges: list[tuple[str, frozenset[str]]] = []
    intermediates: list[str] = []
    root_mol = canonicalize(str(tree.get("molecule", "")))
    stack: list[dict[str, Any]] = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        children = [c for c in (node.get("children") or []) if isinstance(c, dict)]
        if not children:
            continue
        product = canonicalize(str(node.get("molecule", "")))
        if product and product != root_mol:
            intermediates.append(product)
        reactants = frozenset(
            canonicalize(str(child.get("molecule", ""))) for child in children
        )
        if product and "" not in reactants and reactants:
            edges.append((product, reactants))
        stack.extend(children)
    return edges, intermediates


def _all_nodes(tree: dict[str, Any]) -> list[str]:
    if not isinstance(tree, dict):
        return []
    out: list[str] = []
    stack: list[dict[str, Any]] = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        mol = canonicalize(str(node.get("molecule", "")))
        if mol:
            out.append(mol)
        stack.extend(c for c in (node.get("children") or []) if isinstance(c, dict))
    return out


def compute_four_level_leakage(
    solved_trees: list[dict[str, Any]],
    corpus_trees: list[dict[str, Any]],
    target_smiles: list[str] | None = None,
) -> dict[str, Any]:
    """Compute scaffold, within-route reaction, intermediate, and single-route coverage."""
    corpus_root_scaffolds: set[str] = set()
    corpus_nodes: set[str] = set()
    rxn_to_route_ids: dict[tuple[str, frozenset[str]], set[int]] = {}

    for rid, ctree in enumerate(corpus_trees):
        if not isinstance(ctree, dict):
            continue
        scaf = murcko_scaffold(str(ctree.get("molecule", "")))
        if scaf:
            corpus_root_scaffolds.add(scaf)
        corpus_nodes.update(_all_nodes(ctree))
        cedges, _ = route_edges_and_intermediates(ctree)
        for edge in cedges:
            rxn_to_route_ids.setdefault(edge, set()).add(rid)

    scaffold_targets = (
        list(target_smiles)
        if target_smiles is not None
        else [str(t.get("molecule", "")) for t in solved_trees if isinstance(t, dict)]
    )
    scaffold_hits = [
        scaf in corpus_root_scaffolds
        for smi in scaffold_targets
        for scaf in [murcko_scaffold(smi)]
        if scaf
    ]

    rxn_overlaps: list[float] = []
    interm_overlaps: list[float] = []
    full_covers: list[bool] = []
    for stree in solved_trees:
        sedges, sinterms = route_edges_and_intermediates(stree)
        if not sedges:
            continue
        exact_hits = [edge in rxn_to_route_ids for edge in sedges]
        rxn_overlaps.append(sum(exact_hits) / len(sedges))
        if sinterms:
            interm_overlaps.append(
                sum(mol in corpus_nodes for mol in sinterms) / len(sinterms)
            )
        cover_counts: Counter[int] = Counter()
        for edge in sedges:
            for rid in rxn_to_route_ids.get(edge, ()):
                cover_counts[rid] += 1
        best_cover = max(cover_counts.values()) / len(sedges) if cover_counts else 0.0
        full_covers.append(best_cover >= 1.0 - 1e-12)

    def pct(values: list[float] | list[bool]) -> float | None:
        return round(100.0 * mean(float(v) for v in values), 1) if values else None

    return {
        "n_targets": len(scaffold_targets),
        "n_routes": len(rxn_overlaps),
        "scaffold_match_pct": pct(scaffold_hits),
        "reaction_overlap_pct": pct(rxn_overlaps),
        "intermediate_overlap_pct": pct(interm_overlaps),
        "single_route_full_coverage_pct": pct(full_covers),
    }


def load_outcomes(paths: list[Path]) -> dict[str, bool]:
    """Load target outcomes, preferring a solved record across supplied files."""
    outcomes: dict[str, bool] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            target = canonicalize(str(row.get("target", "")))
            if target:
                outcomes[target] = outcomes.get(target, False) or bool(row.get("solved"))
    return outcomes


def load_solved_trees(paths: list[Path]) -> list[dict[str, Any]]:
    trees: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("solved") and isinstance(row.get("final_tree"), dict):
                trees.append(row["final_tree"])
    return trees


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="JSONL with target (and optional route JSON) for each demonstration",
    )
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument(
        "--results",
        nargs="*",
        type=Path,
        default=[],
        help="optional result JSONL files used for outcomes and four-level overlap",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    corpus_targets = []
    corpus_trees: list[dict[str, Any]] = []
    for line in args.corpus.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        target = canonicalize(str(row.get("target", "")))
        molecule = Chem.MolFromSmiles(target) if target else None
        if molecule is not None:
            corpus_targets.append((target, generator.GetFingerprint(molecule)))
        route_raw = row.get("route")
        if isinstance(route_raw, str):
            try:
                parsed = json.loads(route_raw)
                if isinstance(parsed, dict):
                    corpus_trees.append(parsed)
            except json.JSONDecodeError:
                pass
        elif isinstance(route_raw, dict):
            corpus_trees.append(route_raw)

    corpus_set = {target for target, _ in corpus_targets}
    corpus_fingerprints = [fingerprint for _, fingerprint in corpus_targets]

    outcomes = load_outcomes(args.results)
    target_list: list[str] = []
    rows = []
    for target in load_targets(args.targets):
        canonical_target = canonicalize(target)
        molecule = Chem.MolFromSmiles(canonical_target) if canonical_target else None
        if molecule is None:
            continue
        target_list.append(canonical_target)
        fingerprint = generator.GetFingerprint(molecule)
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint,
            corpus_fingerprints,
        )
        maximum = max(similarities) if similarities else 0.0
        row: dict[str, Any] = {
            "target": canonical_target,
            "exact": canonical_target in corpus_set,
            "max_similarity": maximum,
        }
        if canonical_target in outcomes:
            row["solved"] = outcomes[canonical_target]
        rows.append(row)

    near_duplicates = [
        row for row in rows if row["max_similarity"] >= args.threshold
    ]
    near_duplicates_with_outcomes = [
        row for row in near_duplicates if "solved" in row
    ]

    report: dict[str, Any] = {
        "targets": len(rows),
        "exact_matches": sum(row["exact"] for row in rows),
        "at_or_above_threshold": len(near_duplicates),
        "prevalence": len(near_duplicates) / len(rows) if rows else 0.0,
        "near_duplicate_outcomes_available": len(near_duplicates_with_outcomes),
        "near_duplicate_solved": sum(
            bool(row["solved"]) for row in near_duplicates_with_outcomes
        ),
        "threshold": args.threshold,
        "rows": rows,
    }
    solved_trees = load_solved_trees(args.results)
    if solved_trees and corpus_trees:
        report["four_level_leakage"] = compute_four_level_leakage(
            solved_trees,
            corpus_trees,
            target_smiles=target_list,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
