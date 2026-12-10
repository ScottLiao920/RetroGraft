"""Chemistry primitives used by the verifier and repair loop."""

from __future__ import annotations

import csv
import heapq
import json
import pickle
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from rdkit import Chem, DataStructs
from rdkit.Chem import rdChemReactions


@lru_cache(maxsize=500_000)
def canonicalize_smiles(smiles: str) -> str:
    """Return canonical SMILES, or an empty string when parsing fails."""

    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""
    except Exception:
        return ""


class ReactionChecker(Protocol):
    """Protocol implemented by executable reaction-validity checks."""

    def is_valid(self, product: str, reactants: Sequence[str]) -> bool: ...


class PurchasabilityChecker(Protocol):
    """Protocol implemented by fixed building-block catalogs."""

    def is_purchasable(self, smiles: str) -> bool: ...


class StockCatalog:
    """Exact and canonical membership lookup over a fixed stock snapshot."""

    def __init__(self, molecules: Iterable[str]):
        self._molecules = frozenset(
            molecule.strip()
            for molecule in molecules
            if isinstance(molecule, str) and molecule.strip()
        )

    @classmethod
    def from_path(cls, path: str | Path, column: str = "mol") -> "StockCatalog":
        """Load a CSV, line-delimited text file, JSON file, or pickle file."""

        source = Path(path)
        suffix = source.suffix.lower()
        if suffix == ".csv":
            with source.open(newline="", encoding="utf-8") as handle:
                rows = csv.DictReader(handle)
                if not rows.fieldnames or column not in rows.fieldnames:
                    raise ValueError(
                        f"{source} must contain a {column!r} column; "
                        f"found {rows.fieldnames or []}"
                    )
                return cls(row[column] for row in rows)
        if suffix in {".txt", ".smi", ".smiles"}:
            return cls(source.read_text(encoding="utf-8").splitlines())
        if suffix == ".json":
            data = json.loads(source.read_text(encoding="utf-8"))
        elif suffix in {".pkl", ".pickle"}:
            with source.open("rb") as handle:
                data = pickle.load(handle)
        else:
            raise ValueError(f"unsupported stock format: {source}")

        # The public LLM-Syn-Planner snapshot stores its fixed stock in a
        # Syntheseus SmilesListInventory.  The optional `data` dependencies
        # make that class importable while this conversion keeps the planner's
        # internal stock representation independent of Syntheseus.
        if hasattr(data, "_mol_set"):
            data = [
                molecule.smiles
                for molecule in data._mol_set
                if isinstance(getattr(molecule, "smiles", None), str)
            ]
        if isinstance(data, dict):
            data = data.keys()
        if not isinstance(data, (list, tuple, set, frozenset, type({}.keys()))):
            raise ValueError(f"unsupported stock payload in {source}: {type(data)}")
        return cls(data)

    def is_purchasable(self, smiles: str) -> bool:
        if not isinstance(smiles, str) or not smiles:
            return False
        if smiles in self._molecules:
            return True
        canonical = canonicalize_smiles(smiles)
        return bool(canonical and canonical in self._molecules)

    def __len__(self) -> int:
        return len(self._molecules)


class TemplateReactionChecker:
    """Reaction-validity check used in the reported planning experiments.

    The check first tests cardinality-matched template substructure agreement.
    When no exact dictionary entry matches, it ranks template fingerprints by
    reaction-fingerprint similarity and accepts if one of the top candidates
    executes on the proposed product. This mirrors the frozen executable
    criterion used to guide repair and score final routes.
    """

    def __init__(
        self,
        template_path: str | Path,
        fingerprint_path: str | Path,
        *,
        top_n: int = 100,
    ):
        with Path(template_path).open(encoding="utf-8") as handle:
            template_dict = json.load(handle)
        if not isinstance(template_dict, dict):
            raise ValueError("template dictionary must be a JSON object")

        self.template_smarts = list(template_dict.values())
        self.top_n = top_n
        self._by_cardinality: dict[tuple[int, int], list[tuple[list, list]]] = (
            defaultdict(list)
        )
        for smarts in self.template_smarts:
            try:
                product_side, reactant_side = smarts.split(">>")
                reactant_patterns = [
                    Chem.MolFromSmarts(item) for item in reactant_side.split(".")
                ]
                product_patterns = [
                    Chem.MolFromSmarts(item) for item in product_side.split(".")
                ]
                if None in reactant_patterns or None in product_patterns:
                    continue
                self._by_cardinality[
                    (len(reactant_patterns), len(product_patterns))
                ].append((reactant_patterns, product_patterns))
            except Exception:
                continue

        with Path(fingerprint_path).open("rb") as handle:
            fingerprints = pickle.load(handle)
        self._fingerprints = [
            (index, fingerprint)
            for index, fingerprint in enumerate(fingerprints)
            if fingerprint is not None and index < len(self.template_smarts)
        ]
        self._fingerprint_values = [
            fingerprint for _, fingerprint in self._fingerprints
        ]

    @staticmethod
    def _one_to_one_match(patterns: Sequence, molecules: Sequence) -> bool:
        for ordering in permutations(molecules, len(patterns)):
            if all(
                molecule.HasSubstructMatch(pattern)
                for pattern, molecule in zip(patterns, ordering)
            ):
                return True
        return False

    def _exact_substructure_match(
        self,
        product: str,
        reactants: Sequence[str],
    ) -> bool:
        reactant_molecules = [Chem.MolFromSmiles(item) for item in reactants]
        product_molecules = [Chem.MolFromSmiles(product)]
        if None in reactant_molecules or None in product_molecules:
            return False
        candidates = self._by_cardinality.get(
            (len(reactant_molecules), len(product_molecules)),
            [],
        )
        for reactant_patterns, product_patterns in candidates:
            try:
                if self._one_to_one_match(
                    reactant_patterns, reactant_molecules
                ) and self._one_to_one_match(product_patterns, product_molecules):
                    return True
            except Exception:
                continue
        return False

    @staticmethod
    def _template_executes(product: str, template_smarts: str) -> bool:
        try:
            from rdchiral.initialization import (
                rdchiralReactants,
                rdchiralReaction,
            )
            from rdchiral.main import rdchiralRun

            reactant_count = len(template_smarts.split(">>")[0].split("."))
            executable = template_smarts
            if reactant_count > 1:
                executable = "(" + template_smarts.replace(">>", ")>>")
            reaction = rdchiralReaction(executable)
            outputs = rdchiralRun(reaction, rdchiralReactants(product))
            return bool(outputs)
        except Exception:
            return False

    def _similar_template_executes(
        self,
        product: str,
        reactants: Sequence[str],
    ) -> bool:
        if not self._fingerprint_values:
            return False
        try:
            reactant_molecules = [Chem.MolFromSmiles(item) for item in reactants]
            product_molecule = Chem.MolFromSmiles(product)
            if None in reactant_molecules or product_molecule is None:
                return False
            reaction_smarts = (
                ".".join(Chem.MolToSmarts(mol) for mol in reactant_molecules)
                + ">>"
                + Chem.MolToSmarts(product_molecule)
            )
            reaction = rdChemReactions.ReactionFromSmarts(reaction_smarts)
            query = rdChemReactions.CreateDifferenceFingerprintForReaction(reaction)
            similarities = DataStructs.BulkTanimotoSimilarity(
                query, self._fingerprint_values
            )
        except Exception:
            return False

        ranked = heapq.nlargest(
            min(self.top_n, len(similarities)),
            range(len(similarities)),
            key=similarities.__getitem__,
        )
        for ranked_index in ranked:
            template_index = self._fingerprints[ranked_index][0]
            if self._template_executes(product, self.template_smarts[template_index]):
                return True
        return False

    @lru_cache(maxsize=500_000)
    def _match_mode_cached(
        self,
        product: str,
        reactants: tuple[str, ...],
    ) -> str:
        if self._exact_substructure_match(product, reactants):
            return "exact"
        if self._similar_template_executes(product, reactants):
            return "fallback"
        return "invalid"

    def match_mode(self, product: str, reactants: Sequence[str]) -> str:
        """Return ``'exact'``, ``'fallback'``, or ``'invalid'`` for a step."""
        canonical_product = canonicalize_smiles(product)
        canonical_reactants = tuple(canonicalize_smiles(item) for item in reactants)
        if not canonical_product or not canonical_reactants:
            return "invalid"
        if any(not item for item in canonical_reactants):
            return "invalid"
        return self._match_mode_cached(canonical_product, canonical_reactants)

    def is_valid(self, product: str, reactants: Sequence[str]) -> bool:
        return self.match_mode(product, reactants) != "invalid"
