#!/usr/bin/env python3
"""Build the canonical reaction lookup and template-fingerprint cache."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdChemReactions

RDLogger.DisableLog("rdApp.*")


def canonicalize(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(molecule, canonical=True) if molecule else ""
    except Exception:
        return ""


def build_reaction_database(source: Path, destination: Path) -> None:
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("reaction source must map products to reaction strings")
    output: dict[str, list[str]] = {}
    for product, reactions in raw.items():
        canonical_product = canonicalize(product)
        if not canonical_product:
            continue
        reactant_sets = output.setdefault(canonical_product, [])
        for reaction in reactions:
            if not isinstance(reaction, str) or ">>" not in reaction:
                continue
            reactants = reaction.split(">>", 1)[1]
            if reactants and reactants not in reactant_sets:
                reactant_sets.append(reactants)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(output, handle)


def build_template_fingerprints(source: Path, destination: Path) -> None:
    templates = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(templates, dict):
        raise ValueError("template source must be a JSON object")
    fingerprints = []
    for smarts in templates.values():
        try:
            reaction = rdChemReactions.ReactionFromSmarts(smarts)
            fingerprint = rdChemReactions.CreateDifferenceFingerprintForReaction(
                reaction
            )
        except Exception:
            fingerprint = None
        fingerprints.append(fingerprint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(fingerprints, handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reaction-json", type=Path)
    parser.add_argument("--reaction-cache", type=Path)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--template-fingerprints", type=Path)
    args = parser.parse_args()

    if bool(args.reaction_json) != bool(args.reaction_cache):
        parser.error("--reaction-json and --reaction-cache must be used together")
    if bool(args.templates) != bool(args.template_fingerprints):
        parser.error("--templates and --template-fingerprints must be used together")
    if not args.reaction_json and not args.templates:
        parser.error("select at least one cache to build")
    if args.reaction_json:
        build_reaction_database(args.reaction_json, args.reaction_cache)
    if args.templates:
        build_template_fingerprints(
            args.templates,
            args.template_fingerprints,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
