"""Command-line entry point for benchmark planning."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from .chemistry import StockCatalog, TemplateReactionChecker
from .hints import HintProvider, LocalRetroClient, ReactionDatabase
from .io import append_jsonl, load_targets, read_jsonl
from .llm import CodexExecChatClient, OpenAICompatibleChatClient
from .planner import PlannerConfig, RetroGraftPlanner
from .retrieval import FaissRouteRetriever, NullRetriever
from .verifier import RouteVerifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run verifier-guided multiscale retrosynthesis repair."
    )
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--template-fingerprints", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--stock-column", default="mol")
    parser.add_argument("--reaction-db", type=Path)
    parser.add_argument("--route-index", type=Path)
    parser.add_argument(
        "--localretro-url",
        default=os.environ.get("RETROGRAFT_LOCALRETRO_URL"),
    )
    parser.add_argument(
        "--llm-base-url", default=os.environ.get("RETROGRAFT_LLM_BASE_URL")
    )
    parser.add_argument(
        "--llm-api-key",
        default=os.environ.get("RETROGRAFT_LLM_API_KEY"),
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", choices=["api", "codex"], default="api")
    parser.add_argument(
        "--token-parameter",
        choices=["max_tokens", "max_completion_tokens"],
        default="max_completion_tokens",
    )
    parser.add_argument("--max-output-tokens", type=int, default=32_000)
    parser.add_argument("--codex-sandbox", default="read-only")
    parser.add_argument("--codex-timeout", type=float, default=900.0)
    parser.add_argument("--codex-extra-arg", action="append", default=[])
    parser.add_argument("--budget", type=int, default=15)
    parser.add_argument("--recursive-budget", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--stall-window", type=int, default=3)
    parser.add_argument("--rag-k", type=int, default=5)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Optional cumulative token cap per target across revisions, leaf completion, and attempts.",
    )
    parser.add_argument(
        "--retention",
        choices=["latest", "highest_prog"],
        default="latest",
        help="Candidate route retained at revision budget expiry.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.provider == "api" and not args.llm_base_url:
        raise SystemExit("--llm-base-url or RETROGRAFT_LLM_BASE_URL is required")
    if args.provider == "api" and not args.llm_api_key:
        raise SystemExit("--llm-api-key or RETROGRAFT_LLM_API_KEY is required")
    if args.rag_k > 0 and args.route_index is None:
        raise SystemExit("--route-index is required when --rag-k is positive")
    if args.overwrite and args.output.exists():
        args.output.unlink()

    stock = StockCatalog.from_path(args.stock, column=args.stock_column)
    reaction_checker = TemplateReactionChecker(
        args.templates,
        args.template_fingerprints,
    )
    verifier = RouteVerifier(reaction_checker, stock)
    retriever = (
        FaissRouteRetriever(args.route_index)
        if args.route_index is not None and args.rag_k > 0
        else NullRetriever()
    )
    reaction_db = ReactionDatabase.from_path(args.reaction_db)
    localretro = LocalRetroClient(args.localretro_url)
    hints = HintProvider(
        verifier,
        reaction_db=reaction_db,
        retriever=retriever,
        localretro=localretro,
    )
    if args.provider == "codex":
        client = CodexExecChatClient(
            model=args.model,
            sandbox=args.codex_sandbox,
            timeout=args.codex_timeout,
            extra_args=args.codex_extra_arg,
        )
    else:
        client = OpenAICompatibleChatClient(
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            model=args.model,
            max_output_tokens=args.max_output_tokens,
            token_parameter=args.token_parameter,
        )
    config = PlannerConfig(
        top_level_budget=args.budget,
        recursive_budget=args.recursive_budget,
        max_depth=args.max_depth,
        stall_window=args.stall_window,
        retrieved_routes=args.rag_k,
        attempts=args.attempts,
        max_total_tokens=args.max_total_tokens,
        retention_mode=args.retention,
    )
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=retriever,
        config=config,
    )

    targets = load_targets(args.targets)
    selected = targets[args.start : args.end]
    completed = {
        str(record.get("target"))
        for record in read_jsonl(args.output)
        if record.get("target")
    }
    for target in selected:
        if target in completed:
            continue
        start = time.time()
        try:
            record = planner.plan(target)
            record["runtime_seconds"] = time.time() - start
        except Exception as exc:
            record = {
                "target": target,
                "solved": False,
                "error": f"{type(exc).__name__}: {exc}",
                "runtime_seconds": time.time() - start,
                "config": {
                    "top_level_budget": config.top_level_budget,
                    "recursive_budget": config.recursive_budget,
                    "max_depth": config.max_depth,
                    "stall_window": config.stall_window,
                    "retrieved_routes": config.retrieved_routes,
                    "attempts": config.attempts,
                    "max_total_tokens": config.max_total_tokens,
                    "retention_mode": config.retention_mode,
                },
            }
        append_jsonl(args.output, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
