"""Verifier diagnostics and optional reaction hints."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Sequence

import requests

from .chemistry import (
    PurchasabilityChecker,
    canonicalize_smiles,
)
from .retrieval import NullRetriever, RouteRetriever
from .verifier import RouteTree, RouteVerifier, VerificationResult


class ReactionDatabase:
    """Canonical product-to-reactants lookup used by the zero-call fast path."""

    def __init__(self, reactions: dict[str, Sequence[str]] | None = None):
        self.reactions = reactions or {}

    @classmethod
    def from_path(cls, path: str | Path | None) -> "ReactionDatabase":
        if path is None:
            return cls()
        source = Path(path)
        if source.suffix.lower() == ".json":
            data = json.loads(source.read_text(encoding="utf-8"))
        elif source.suffix.lower() in {".pkl", ".pickle"}:
            with source.open("rb") as handle:
                data = pickle.load(handle)
        else:
            raise ValueError(f"unsupported reaction-database format: {source}")
        if not isinstance(data, dict):
            raise ValueError("reaction database must map products to reactant strings")
        return cls(data)

    def stock_complete(
        self,
        product: str,
        stock: PurchasabilityChecker,
        *,
        limit: int = 5,
    ) -> list[list[str]]:
        canonical_product = canonicalize_smiles(product)
        output: list[list[str]] = []
        for reactant_string in self.reactions.get(canonical_product, []):
            if isinstance(reactant_string, (list, tuple)):
                reactants = list(reactant_string)
            else:
                reactants = str(reactant_string).split(".")
            canonical_reactants = [
                canonicalize_smiles(item) for item in reactants if item
            ]
            if not canonical_reactants or any(not item for item in canonical_reactants):
                continue
            if canonical_product in canonical_reactants:
                continue
            if all(stock.is_purchasable(item) for item in canonical_reactants):
                output.append(canonical_reactants)
                if len(output) >= limit:
                    break
        return output


class LocalRetroClient:
    """Small REST client for optional single-step repair hints."""

    def __init__(self, url: str | None, timeout: float = 15.0):
        self.url = url
        self.timeout = timeout

    def predict(self, product: str, top_k: int = 20) -> list[list[str]]:
        if not self.url:
            return []
        try:
            response = requests.post(
                self.url,
                json={"smiles": product, "top_k": top_k},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError):
            return []
        output = []
        for item in payload if isinstance(payload, list) else []:
            if not isinstance(item, dict):
                continue
            precursors = item.get("precursors") or []
            if isinstance(precursors, str):
                precursors = precursors.split(".")
            if isinstance(precursors, list):
                output.append([str(value) for value in precursors])
        return output


class HintProvider:
    """Constructs filtered disconnections and human-readable verifier feedback."""

    def __init__(
        self,
        verifier: RouteVerifier,
        reaction_db: ReactionDatabase | None = None,
        retriever: RouteRetriever | None = None,
        localretro: LocalRetroClient | None = None,
        *,
        hint_limit: int = 5,
        path_rag_k: int = 2,
    ):
        self.verifier = verifier
        self.reaction_db = reaction_db or ReactionDatabase()
        self.retriever = retriever or NullRetriever()
        self.localretro = localretro or LocalRetroClient(None)
        self.hint_limit = hint_limit
        self.path_rag_k = path_rag_k

    def stock_complete_disconnections(
        self,
        product: str,
        *,
        limit: int | None = None,
    ) -> list[list[str]]:
        return self.reaction_db.stock_complete(
            product,
            self.verifier.stock,
            limit=limit or self.hint_limit,
        )

    def grounded_disconnections(
        self,
        product: str,
        *,
        limit: int | None = None,
    ) -> list[tuple[str, list[str]]]:
        limit = limit or self.hint_limit
        direct = self.stock_complete_disconnections(product, limit=limit)
        if direct:
            return [("DB-STOCK", reactants) for reactants in direct]

        canonical_product = canonicalize_smiles(product)
        stock_complete: list[list[str]] = []
        grounded: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for proposal in self.localretro.predict(product, top_k=max(20, limit)):
            canonical_reactants = [canonicalize_smiles(item) for item in proposal]
            if not canonical_reactants or any(not item for item in canonical_reactants):
                continue
            if canonical_product in canonical_reactants:
                continue
            identity = tuple(sorted(canonical_reactants))
            if identity in seen:
                continue
            seen.add(identity)
            if not self.verifier.reaction_checker.is_valid(
                canonical_product, canonical_reactants
            ):
                continue
            if all(
                self.verifier.stock.is_purchasable(item) for item in canonical_reactants
            ):
                stock_complete.append(canonical_reactants)
            else:
                grounded.append(canonical_reactants)

        output = [("MODEL-STOCK", item) for item in stock_complete[:limit]]
        remaining = max(0, limit - len(output))
        output.extend(("MODEL-GROUNDED", item) for item in grounded[:remaining])
        return output

    def build_feedback(
        self,
        tree: RouteTree | None,
        target: str,
        result: VerificationResult,
    ) -> str:
        if not isinstance(tree, dict):
            return (
                "The output was not a parseable route tree. Return one JSON tree "
                "inside <route> and </route> tags."
            )

        lines = [
            "<route_audit>",
            f"steps: {len(result.steps)}",
            f"invalid_steps: {sum(not step.valid for step in result.steps)}",
            "</route_audit>",
        ]
        if "root_mismatch" in result.route_failures:
            lines.extend(
                [
                    "ROOT MISMATCH: the canonical route root must equal the target.",
                    f"target: {target}",
                    f"route root: {tree.get('molecule', '')}",
                ]
            )

        for step in result.steps:
            if step.valid:
                lines.append(
                    f"Step {step.index + 1} OK: "
                    f"{step.product} <- {'.'.join(step.reactants)}"
                )
                continue
            lines.extend(
                [
                    f"Step {step.index + 1} INVALID:",
                    f"  proposed: {step.product} <- {'.'.join(step.reactants)}",
                    f"  failures: {', '.join(step.failures)}",
                ]
            )
            if "reaction_invalid" in step.failures:
                options = self.grounded_disconnections(step.product)
                if options:
                    lines.append(
                        "  Verified candidate disconnections; copy reactants exactly:"
                    )
                    for index, (source, reactants) in enumerate(options, start=1):
                        lines.append(
                            f"    {index}. [{source}] "
                            f"{step.product} <- {' + '.join(reactants)}"
                        )
                for index, example in enumerate(
                    self.retriever.retrieve(step.product, self.path_rag_k),
                    start=1,
                ):
                    lines.append(
                        f"  Similar-route demonstration {index}: "
                        f"{example['route'][:300]}"
                    )

        nonstock = [
            failure.split(":", 1)[1]
            for failure in result.route_failures
            if failure.startswith("nonstock_leaf:")
        ]
        if nonstock:
            lines.append("NON-STOCK LEAVES:")
        for leaf in nonstock:
            lines.append(f"  leaf: {leaf}")
            for index, (source, reactants) in enumerate(
                self.grounded_disconnections(leaf),
                start=1,
            ):
                lines.append(
                    f"    {index}. [{source}] {leaf} <- {' + '.join(reactants)}"
                )
            for index, example in enumerate(
                self.retriever.retrieve(leaf, self.path_rag_k),
                start=1,
            ):
                lines.append(
                    f"    Similar-route demonstration {index}: "
                    f"{example['route'][:300]}"
                )

        structural = [
            failure
            for failure in result.route_failures
            if not failure.startswith("nonstock_leaf:")
        ]
        if structural:
            lines.append("Route-level failures: " + ", ".join(structural))
        lines.append(
            "Revise the complete connected tree. Every reaction must pass the "
            "reaction check and every terminal molecule must be in stock."
        )
        return "\n".join(lines)
