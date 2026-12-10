"""Verifier-guided complete-route revision and recursive leaf completion."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .chemistry import canonicalize_smiles
from .hints import HintProvider
from .llm import ChatClient
from .prompts import initial_route_prompt, revision_prompt
from .retrieval import NullRetriever, RouteRetriever
from .verifier import RouteTree, RouteVerifier

ROUTE_PATTERN = re.compile(r"<route>(.+?)</route>", re.DOTALL)
FENCED_JSON_PATTERN = re.compile(
    r"```(?:json)?\s*(\{.+?\})\s*```",
    re.DOTALL,
)


@dataclass(frozen=True)
class PlannerConfig:
    top_level_budget: int = 15
    recursive_budget: int = 5
    max_depth: int = 2
    stall_window: int = 3
    retrieved_routes: int = 5
    attempts: int = 1
    max_total_tokens: int | None = None
    retention_mode: str = "latest"

    def validate(self) -> None:
        if self.top_level_budget < 1:
            raise ValueError("top_level_budget must be positive")
        if self.recursive_budget < 1:
            raise ValueError("recursive_budget must be positive")
        if self.max_depth < 0:
            raise ValueError("max_depth cannot be negative")
        if self.stall_window < 1:
            raise ValueError("stall_window must be positive")
        if self.retrieved_routes < 0:
            raise ValueError("retrieved_routes cannot be negative")
        if self.attempts < 1:
            raise ValueError("attempts must be positive")
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive when set")
        if self.retention_mode not in {"latest", "highest_prog"}:
            raise ValueError("retention_mode must be 'latest' or 'highest_prog'")


def parse_route(text: str) -> RouteTree | None:
    match = ROUTE_PATTERN.search(text or "")
    if match is None:
        match = FENCED_JSON_PATTERN.search(text or "")
    if match is None:
        return None
    try:
        route = json.loads(match.group(1).strip())
    except (json.JSONDecodeError, TypeError):
        return None
    return route if isinstance(route, dict) else None


class RetroGraftPlanner:
    """Implements the paper's verifier-gated multiscale repair policy."""

    def __init__(
        self,
        verifier: RouteVerifier,
        client: ChatClient,
        hints: HintProvider,
        retriever: RouteRetriever | None = None,
        config: PlannerConfig | None = None,
    ):
        self.verifier = verifier
        self.client = client
        self.hints = hints
        self.retriever = retriever or NullRetriever()
        self.config = config or PlannerConfig()
        self.config.validate()

    def _tokens_used(self, usage_start: int) -> int:
        return sum(u.effective_tokens for u in self.client.usages[usage_start:])

    def _token_budget_exhausted(self, usage_start: int) -> bool:
        return (
            self.config.max_total_tokens is not None
            and self._tokens_used(usage_start) >= self.config.max_total_tokens
        )

    def _token_budget_exceeded(self, usage_start: int) -> bool:
        return (
            self.config.max_total_tokens is not None
            and self._tokens_used(usage_start) > self.config.max_total_tokens
        )

    def plan(self, target: str) -> dict[str, Any]:
        """Run fresh attempts and stop after the first accepted route."""

        attempt_records = []
        final_route: RouteTree | None = None
        accepted = False
        usage_start = len(self.client.usages)

        for attempt_index in range(self.config.attempts):
            if self._token_budget_exhausted(usage_start):
                break
            route, trace = self._repair(
                target,
                budget=self.config.top_level_budget,
                depth=self.config.max_depth,
                seen=frozenset(),
                usage_start=usage_start,
            )
            result = self.verifier.verify(route, target)
            within_budget = not self._token_budget_exceeded(usage_start)
            attempt_accepted = bool(result.accepted and within_budget)
            attempt_records.append(
                {
                    "attempt": attempt_index + 1,
                    "accepted": attempt_accepted,
                    "trace": trace,
                }
            )
            if route is not None:
                final_route = route
            if attempt_accepted:
                accepted = True
                break

        usages = [usage.to_dict() for usage in self.client.usages[usage_start:]]
        total_tokens = self._tokens_used(usage_start)
        if accepted:
            stop_reason = "accepted"
        elif self._token_budget_exhausted(usage_start):
            stop_reason = "token_budget_exhausted"
        else:
            stop_reason = "budget_exhausted"
        return {
            "target": target,
            "solved": accepted,
            "stop_reason": stop_reason,
            "total_tokens": total_tokens,
            "final_tree": final_route,
            "attempts": attempt_records,
            "usage": usages,
            "config": asdict(self.config),
        }

    def _repair(
        self,
        target: str,
        *,
        budget: int,
        depth: int,
        seen: frozenset[str],
        usage_start: int,
    ) -> tuple[RouteTree | None, list[dict[str, Any]]]:
        demonstrations = self.retriever.retrieve(
            target,
            self.config.retrieved_routes,
        )
        initial = initial_route_prompt(target, demonstrations)
        messages = [{"role": "user", "content": initial}]
        latest_parseable: RouteTree | None = None
        best_parseable: RouteTree | None = None
        best_progress = (-1, -10**9)
        trace: list[dict[str, Any]] = []
        last_progress = (-1, -99)
        stalled = 0

        for iteration in range(budget):
            if self._token_budget_exhausted(usage_start):
                trace.append(
                    {
                        "stage": "budget_stop",
                        "depth": depth,
                        "reason": "token_budget_exhausted",
                    }
                )
                break
            response = self.client.complete(messages)
            over_budget = self._token_budget_exceeded(usage_start)
            route = parse_route(response)
            result = self.verifier.verify(route, target)
            nonstock_count = len(self.verifier.nonstock_leaf_nodes(route))
            progress = (
                (result.valid_step_count, -nonstock_count)
                if isinstance(route, dict)
                else (0, -99)
            )
            if route is not None and not over_budget:
                latest_parseable = route
                if progress > best_progress:
                    best_progress = progress
                    best_parseable = route
            event: dict[str, Any] = {
                "stage": "revision",
                "depth": depth,
                "iteration": iteration + 1,
                "parsed": route is not None,
                "accepted": bool(result.accepted and not over_budget),
                "over_budget": over_budget,
                "valid_steps": result.valid_step_count,
                "exact_match_steps": result.exact_match_step_count,
                "fallback_match_steps": result.fallback_match_step_count,
                "steps": len(result.steps),
                "reaction_failure": result.has_reaction_failure,
                "nonstock_leaves": nonstock_count,
                "route_failures": result.route_failures,
            }
            if iteration == 0:
                # Retain the first proposal needed by the candidate-bottleneck audit.
                event["candidate_tree"] = route
            trace.append(event)
            if over_budget:
                trace.append(
                    {
                        "stage": "budget_stop",
                        "depth": depth,
                        "reason": "token_budget_exceeded",
                    }
                )
                break
            if result.accepted:
                return route, trace

            stalled = stalled + 1 if progress <= last_progress else 0
            last_progress = progress
            if stalled >= self.config.stall_window and iteration < budget - 2:
                messages = [{"role": "user", "content": initial}]
                stalled = 0
                last_progress = (-1, -99)
                trace.append(
                    {
                        "stage": "history_reset",
                        "depth": depth,
                        "after_iteration": iteration + 1,
                    }
                )
                continue

            feedback = self.hints.build_feedback(route, target, result)
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": revision_prompt(feedback)})

        selected_route = (
            best_parseable
            if self.config.retention_mode == "highest_prog"
            else latest_parseable
        )
        if selected_route is None or depth <= 0:
            return selected_route, trace

        terminal_result = self.verifier.verify(selected_route, target)
        if terminal_result.has_reaction_failure:
            trace.append(
                {
                    "stage": "leaf_gate",
                    "depth": depth,
                    "entered": False,
                    "reason": "reaction_failure",
                }
            )
            return selected_route, trace

        leaf_nodes = self.verifier.nonstock_leaf_nodes(selected_route)
        trace.append(
            {
                "stage": "leaf_gate",
                "depth": depth,
                "entered": bool(leaf_nodes),
                "nonstock_leaves": len(leaf_nodes),
            }
        )
        for leaf in leaf_nodes:
            leaf_smiles = str(leaf.get("molecule", ""))
            canonical_leaf = canonicalize_smiles(leaf_smiles)
            if not canonical_leaf or canonical_leaf in seen:
                continue

            direct = self.hints.stock_complete_disconnections(
                canonical_leaf,
                limit=1,
            )
            if direct:
                leaf["children"] = [
                    {"molecule": reactant, "children": []} for reactant in direct[0]
                ]
                trace.append(
                    {
                        "stage": "leaf_completion",
                        "depth": depth,
                        "leaf": canonical_leaf,
                        "source": "reaction_database",
                        "grafted": True,
                        "llm_calls": 0,
                    }
                )
                continue

            if self._token_budget_exhausted(usage_start):
                trace.append(
                    {
                        "stage": "budget_stop",
                        "depth": depth,
                        "reason": "token_budget_exhausted",
                    }
                )
                break

            usage_before = len(self.client.usages)
            subroute, subtrace = self._repair(
                canonical_leaf,
                budget=self.config.recursive_budget,
                depth=depth - 1,
                seen=seen | {canonical_leaf},
                usage_start=usage_start,
            )
            subresult = self.verifier.verify(subroute, canonical_leaf)
            grafted = bool(
                isinstance(subroute, dict)
                and subresult.accepted
                and not self._token_budget_exceeded(usage_start)
                and canonicalize_smiles(str(subroute.get("molecule", "")))
                == canonical_leaf
            )
            if grafted:
                leaf["children"] = subroute.get("children", [])
            trace.append(
                {
                    "stage": "leaf_completion",
                    "depth": depth,
                    "leaf": canonical_leaf,
                    "source": "recursive_generation",
                    "grafted": grafted,
                    "llm_calls": len(self.client.usages) - usage_before,
                    "subtrace": subtrace,
                }
            )

        final_result = self.verifier.verify(selected_route, target)
        trace.append(
            {
                "stage": "final_verification",
                "depth": depth,
                "accepted": bool(
                    final_result.accepted
                    and not self._token_budget_exceeded(usage_start)
                ),
                "route_failures": final_result.route_failures,
            }
        )
        return selected_route, trace
