#!/usr/bin/env python
"""Run one Syntheseus search baseline and append JSONL/CSV experiment records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
import traceback
from pathlib import Path
from typing import Iterable

from syntheseus import Molecule
from syntheseus.search.algorithms.best_first.retro_star import RetroStarSearch
from syntheseus.search.algorithms.mcts.molset import MolSetMCTS
from syntheseus.search.analysis.route_extraction import iter_routes_cost_order
from syntheseus.search.mol_inventory import BaseMolInventory
from syntheseus.search.node_evaluation.common import (
    ConstantNodeEvaluator,
    HasSolutionValueFunction,
    ReactionModelLogProbCost,
)

class StringSetInventory(BaseMolInventory):
    """Terminal stock inventory backed by canonical SMILES strings."""

    def __init__(self, stock_path: Path):
        start = time.time()
        self.stock_path = stock_path
        self._smiles = {line.strip() for line in stock_path.open() if line.strip()}
        self.load_seconds = time.time() - start

    def is_purchasable(self, mol: Molecule) -> bool:
        return mol.smiles in self._smiles


def load_targets(path: Path, limit: int | None = None, offset: int = 0) -> list[str]:
    rows = [line.strip().split()[0] for line in path.open() if line.strip()]
    rows = rows[offset:]
    return rows if limit is None else rows[:limit]


def build_model(args):
    if args.model == "retrostar-template-mlp":
        from syntheseus_retro_star_benchmark import RetroStarReactionModel

        if args.template_mlp_checkpoint is None or args.template_file is None:
            raise ValueError(
                "retrostar-template-mlp requires --template-mlp-checkpoint "
                "and --template-file"
            )
        retro_device = -1 if args.device == "cpu" else int(args.device.split(":")[-1])
        return RetroStarReactionModel(
            model_checkpoint=str(args.template_mlp_checkpoint),
            template_file=str(args.template_file),
            expansion_topk=args.expansion_topk,
            device=retro_device,
            use_cache=True,
        )
    if args.model_dir is None:
        raise ValueError(f"{args.model} requires --model-dir")
    if args.model == "localretro":
        from syntheseus.reaction_prediction.inference.local_retro import LocalRetroModel

        return LocalRetroModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "graph2edits":
        from syntheseus.reaction_prediction.inference.graph2edits import Graph2EditsModel

        return Graph2EditsModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "chemformer":
        from syntheseus.reaction_prediction.inference.chemformer import ChemformerModel

        return ChemformerModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "gln":
        from syntheseus.reaction_prediction.inference.gln import GLNModel

        return GLNModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "rootaligned":
        from syntheseus.reaction_prediction.inference.root_aligned import RootAlignedModel

        return RootAlignedModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "megan":
        from syntheseus.reaction_prediction.inference.megan import MEGANModel

        return MEGANModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "mhnreact":
        from syntheseus.reaction_prediction.inference.mhnreact import MHNreactModel

        return MHNreactModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    if args.model == "retroknn":
        from syntheseus.reaction_prediction.inference.retro_knn import RetroKNNModel

        return RetroKNNModel(model_dir=str(args.model_dir), device=args.device, use_cache=True)
    raise ValueError(f"unknown model: {args.model}")


def build_search(args, model, inventory):
    common = dict(
        reaction_model=model,
        mol_inventory=inventory,
        limit_reaction_model_calls=args.max_calls,
        limit_iterations=args.max_iterations,
        time_limit_s=args.time_limit_s,
        max_expansion_depth=args.max_depth,
        expand_purchasable_mols=False,
        prevent_repeat_mol_in_trees=True,
        stop_on_first_solution=True,
    )
    if args.algorithm == "retro_star":
        if args.value_fn == "retrostar-mlp":
            from syntheseus_retro_star_benchmark import RetroStarValueMLP

            value_device = -1 if args.device == "cpu" else int(args.device.split(":")[-1])
            if args.value_checkpoint is None:
                raise ValueError("retrostar-mlp requires --value-checkpoint")
            value_function = RetroStarValueMLP(
                model_checkpoint=str(args.value_checkpoint), device=value_device
            )
        else:
            value_function = ConstantNodeEvaluator(0.0)
        return RetroStarSearch(
            **common,
            and_node_cost_fn=ReactionModelLogProbCost(normalize=False),
            value_function=value_function,
        )
    if args.algorithm == "mcts":
        return MolSetMCTS(
            **common,
            reward_function=HasSolutionValueFunction(),
            value_function=HasSolutionValueFunction(),
            bound_constant=args.mcts_bound_constant,
            random_state=random.Random(args.seed),
        )
    raise ValueError(f"unknown algorithm: {args.algorithm}")


def iter_route_rxns(graph, max_routes: int = 1) -> Iterable[list[str]]:
    try:
        for route_nodes in iter_routes_cost_order(graph, max_routes=max_routes):
            synthesis_graph = graph.to_synthesis_graph(nodes=route_nodes)
            yield [rxn.reaction_smiles for rxn in synthesis_graph.nodes()]
    except Exception:
        return


def summarize_graph(graph, model, elapsed_s: float) -> dict:
    routes = list(iter_route_rxns(graph, max_routes=1))
    first_solution_time = model.num_calls() if graph.root_node.has_solution else "inf"
    return {
        "solved": bool(graph.root_node.has_solution),
        "first_solution_time": first_solution_time,
        "num_graph_nodes": len(graph),
        "reaction_model_calls": model.num_calls(),
        "elapsed_s": elapsed_s,
        "route_reaction_smiles": routes[0] if routes else [],
    }


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    existing: list[dict] = []
    if path.exists():
        with path.open() as f:
            existing = list(csv.DictReader(f))
    grouped: dict[tuple[str, str, str, str, str], list[dict]] = {}
    for row in existing + rows:
        key = (
            row["run_id"],
            row["dataset"],
            row["algorithm"],
            row["model"],
            row["stock_path"],
        )
        grouped.setdefault(key, []).append(row)
    out_rows: list[dict] = []
    for key, group in sorted(grouped.items()):
        solved = sum(str(r.get("solved")) == "True" for r in group)
        n = len(group)
        calls = [float(r["reaction_model_calls"]) for r in group if r.get("reaction_model_calls")]
        expansions = [
            float(r["first_solution_time"])
            for r in group
            if r.get("first_solution_time")
            and r.get("first_solution_time") not in ("inf", "Infinity", "nan", "NaN")
        ]
        failures = sum(1 for r in group if r.get("error"))
        out_rows.append(
            {
                "run_id": key[0],
                "dataset": key[1],
                "algorithm": key[2],
                "model": key[3],
                "stock_path": key[4],
                "n_targets": n,
                "solved_count": solved,
                "success_rate": solved / n if n else 0.0,
                "avg_reaction_model_calls": sum(calls) / len(calls) if calls else "",
                "avg_first_solution_time": sum(expansions) / len(expansions) if expansions else "",
                "failures": failures,
            }
        )
    fields = [
        "run_id",
        "dataset",
        "algorithm",
        "model",
        "stock_path",
        "n_targets",
        "solved_count",
        "success_rate",
        "avg_reaction_model_calls",
        "avg_first_solution_time",
        "failures",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)


def safe_float(x):
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--stock", required=True, type=Path)
    parser.add_argument("--algorithm", choices=["retro_star", "mcts"], required=True)
    parser.add_argument(
        "--model",
        choices=[
            "retrostar-template-mlp",
            "localretro",
            "graph2edits",
            "chemformer",
            "gln",
            "rootaligned",
            "megan",
            "mhnreact",
            "retroknn",
        ],
        required=True,
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-calls", type=int, default=500)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--max-depth", type=int, default=50)
    parser.add_argument("--expansion-topk", type=int, default=50)
    parser.add_argument("--time-limit-s", type=float, default=300.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--mcts-bound-constant", type=float, default=100.0)
    parser.add_argument("--value-fn", choices=["zero", "retrostar-mlp"], default="zero")
    parser.add_argument("--template-mlp-checkpoint", type=Path)
    parser.add_argument("--template-file", type=Path)
    parser.add_argument("--value-checkpoint", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-jsonl", type=Path, default=Path("results_partial.jsonl"))
    parser.add_argument("--summary-csv", type=Path, default=Path("results_summary.csv"))
    args = parser.parse_args()

    run_id = args.run_id.replace("_", "-")
    if args.algorithm == "mcts" and args.dataset == "PaRoutes200" and "mcts-more-models" in run_id:
        print(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "dataset": args.dataset,
                    "algorithm": args.algorithm,
                    "model": args.model,
                    "skipped": True,
                    "reason": "PaRoutes200 disabled for MCTS more-models sweep",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    targets = load_targets(args.targets, limit=args.limit, offset=args.offset)
    inventory = StringSetInventory(args.stock)
    model = build_model(args)
    search = build_search(args, model, inventory)

    rows: list[dict] = []
    for idx, smiles in enumerate(targets, start=args.offset):
        target_start = time.time()
        base = {
            "run_id": args.run_id,
            "dataset": args.dataset,
            "target_index": idx,
            "target_smiles": smiles,
            "algorithm": args.algorithm,
            "model": args.model,
            "checkpoint": str(
                getattr(model, "model_dir", args.template_mlp_checkpoint or "")
            ),
            "stock_path": str(args.stock),
            "stock_size": len(inventory._smiles),
            "stock_load_seconds": inventory.load_seconds,
            "stock_used_as_terminal_inventory": True,
            "search_budget_calls": args.max_calls,
            "search_budget_iterations": args.max_iterations,
            "expansion_topk": args.expansion_topk,
            "device": args.device,
        }
        try:
            graph, _ = search.run_from_mol(Molecule(smiles, canonicalize=True, make_rdkit_mol=False))
            row = {**base, **summarize_graph(graph, model, time.time() - target_start), "error": ""}
        except Exception as exc:
            row = {
                **base,
                "solved": False,
                "first_solution_time": "inf",
                "num_graph_nodes": "",
                "reaction_model_calls": model.num_calls() if hasattr(model, "num_calls") else "",
                "elapsed_s": time.time() - target_start,
                "route_reaction_smiles": [],
                "error": repr(exc),
                "traceback_tail": traceback.format_exc(limit=6),
            }
        row = {k: safe_float(v) for k, v in row.items()}
        rows.append(row)
        append_jsonl(args.output_jsonl, [row])
        print(json.dumps(row, sort_keys=True), flush=True)
        search.reset()

    write_summary_csv(args.summary_csv, rows)


if __name__ == "__main__":
    main()
