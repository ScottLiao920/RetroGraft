"""Executable route verification and verifier-state extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from .chemistry import (
    PurchasabilityChecker,
    ReactionChecker,
    canonicalize_smiles,
)

RouteTree = dict[str, Any]


@dataclass
class StepResult:
    index: int
    product: str
    reactants: list[str]
    canonical_product: str
    canonical_reactants: list[str]
    failures: list[str] = field(default_factory=list)
    molecule_set_after: list[str] = field(default_factory=list)
    match_mode: str = "invalid"

    @property
    def valid(self) -> bool:
        return not self.failures

    @property
    def reaction_valid(self) -> bool:
        return "reaction_invalid" not in self.failures


@dataclass
class VerificationResult:
    accepted: bool
    steps: list[StepResult]
    route_failures: list[str]
    final_molecule_set: list[str]

    @property
    def valid_step_count(self) -> int:
        return sum(step.valid for step in self.steps)

    @property
    def has_reaction_failure(self) -> bool:
        return any(not step.reaction_valid for step in self.steps)

    @property
    def exact_match_step_count(self) -> int:
        return sum(step.match_mode == "exact" for step in self.steps)

    @property
    def fallback_match_step_count(self) -> int:
        return sum(step.match_mode == "fallback" for step in self.steps)


def tree_to_steps(tree: RouteTree | None) -> list[tuple[str, list[str]]]:
    """Return internal product-reactant steps in breadth-first order."""

    if not isinstance(tree, dict):
        return []
    output: list[tuple[str, list[str]]] = []
    queue: list[RouteTree] = [tree]
    while queue:
        node = queue.pop(0)
        children = node.get("children") or []
        if not isinstance(children, list) or not children:
            continue
        product = node.get("molecule")
        reactants = [
            child.get("molecule") for child in children if isinstance(child, dict)
        ]
        if isinstance(product, str) and len(reactants) == len(children):
            if all(isinstance(item, str) and item for item in reactants):
                output.append((product, list(reactants)))
        queue.extend(child for child in children if isinstance(child, dict))
    return output


def iter_leaf_nodes(tree: RouteTree | None) -> Iterator[RouteTree]:
    """Yield leaf dictionaries by pointer, preserving tree order."""

    if not isinstance(tree, dict):
        return
    children = tree.get("children") or []
    if not isinstance(children, list) or not children:
        yield tree
        return
    for child in children:
        if isinstance(child, dict):
            yield from iter_leaf_nodes(child)


def extract_leaf_smiles(tree: RouteTree | None) -> list[str]:
    return [
        str(node.get("molecule"))
        for node in iter_leaf_nodes(tree)
        if node.get("molecule")
    ]


class RouteVerifier:
    """Checks route structure, reaction validity, and terminal stock coverage."""

    def __init__(
        self,
        reaction_checker: ReactionChecker,
        stock: PurchasabilityChecker,
    ):
        self.reaction_checker = reaction_checker
        self.stock = stock

    def verify(self, tree: RouteTree | None, target: str) -> VerificationResult:
        route_failures: list[str] = []
        if not isinstance(tree, dict):
            return VerificationResult(False, [], ["no_tree"], [])

        canonical_target = canonicalize_smiles(target)
        canonical_root = canonicalize_smiles(str(tree.get("molecule", "")))
        if not canonical_target:
            route_failures.append("invalid_target")
        if canonical_root != canonical_target:
            route_failures.append("root_mismatch")

        raw_steps = tree_to_steps(tree)
        if not raw_steps:
            route_failures.append("no_steps")
            return VerificationResult(False, [], route_failures, [])

        molecule_set = [canonical_target]
        seen_steps: set[tuple[str, tuple[str, ...]]] = set()
        step_results: list[StepResult] = []

        for index, (product, reactants) in enumerate(raw_steps):
            canonical_product = canonicalize_smiles(product)
            canonical_reactants = [canonicalize_smiles(item) for item in reactants]
            failures: list[str] = []

            if any(not item for item in molecule_set):
                failures.append("invalid_molecule_set")
            if not canonical_product or any(not item for item in canonical_reactants):
                failures.append("invalid_smiles")
                step_match_mode = "invalid"
                reaction_valid = False
            elif hasattr(self.reaction_checker, "match_mode"):
                step_match_mode = self.reaction_checker.match_mode(
                    canonical_product, canonical_reactants
                )
                reaction_valid = step_match_mode != "invalid"
            else:
                reaction_valid = self.reaction_checker.is_valid(
                    canonical_product, canonical_reactants
                )
                step_match_mode = "exact" if reaction_valid else "invalid"
            if not reaction_valid:
                failures.append("reaction_invalid")

            if index == 0 and set(molecule_set) != {canonical_target}:
                failures.append("invalid_start_state")
            if canonical_product not in molecule_set:
                failures.append("disconnected_product")
            if canonical_product and canonical_product in canonical_reactants:
                failures.append("self_loop")

            new_molecule_set = sorted(
                (set(molecule_set) | set(canonical_reactants)) - {canonical_product}
            )
            if any(not item for item in new_molecule_set):
                failures.append("invalid_updated_molecule_set")

            identity = (canonical_product, tuple(sorted(canonical_reactants)))
            if identity in seen_steps:
                failures.append("duplicate_step")
            seen_steps.add(identity)
            molecule_set = new_molecule_set

            step_results.append(
                StepResult(
                    index=index,
                    product=product,
                    reactants=list(reactants),
                    canonical_product=canonical_product,
                    canonical_reactants=canonical_reactants,
                    failures=failures,
                    molecule_set_after=list(molecule_set),
                    match_mode=step_match_mode,
                )
            )

        for molecule in molecule_set:
            if not molecule:
                route_failures.append("empty_terminal")
            elif not self.stock.is_purchasable(molecule):
                route_failures.append(f"nonstock_leaf:{molecule}")

        canonical_tree_leaves = {
            canonical
            for canonical in (
                canonicalize_smiles(item) for item in extract_leaf_smiles(tree)
            )
            if canonical
        }
        if canonical_tree_leaves != set(molecule_set):
            route_failures.append("leaf_set_mismatch")

        accepted = (
            not route_failures
            and bool(step_results)
            and all(step.valid for step in step_results)
        )
        return VerificationResult(
            accepted,
            step_results,
            route_failures,
            list(molecule_set),
        )

    def nonstock_leaf_nodes(self, tree: RouteTree | None) -> list[RouteTree]:
        output = []
        for node in iter_leaf_nodes(tree):
            molecule = str(node.get("molecule", ""))
            canonical = canonicalize_smiles(molecule)
            if canonical and not self.stock.is_purchasable(canonical):
                output.append(node)
        return output

    def progress(
        self,
        tree: RouteTree | None,
        target: str,
    ) -> tuple[int, int]:
        """Lexicographic progress used by the history-reset controller."""

        if not isinstance(tree, dict):
            return (0, -99)
        result = self.verify(tree, target)
        nonstock_count = len(self.nonstock_leaf_nodes(tree))
        return (result.valid_step_count, -nonstock_count)
