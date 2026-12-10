#!/usr/bin/env python3
"""Convert the public LLM-Syn-Planner bundle into RetroGraft inputs."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_pickle(path: Path) -> Any:
    # Only load the pinned public snapshot verified by fetch_public_data.py.
    with path.open("rb") as handle:
        return pickle.load(handle)


def target_from_route(route: Any) -> str:
    if not isinstance(route, list) or not route or not isinstance(route[0], str):
        return ""
    return route[0].split(">>", 1)[0]


def write_targets(path: Path, targets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(targets) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source
    output = args.output
    (output / "benchmarks").mkdir(parents=True, exist_ok=True)
    (output / "templates").mkdir(parents=True, exist_ok=True)
    (output / "stock").mkdir(parents=True, exist_ok=True)
    (output / "reactions").mkdir(parents=True, exist_ok=True)
    (output / "routes").mkdir(parents=True, exist_ok=True)

    easy = [str(item) for item in load_pickle(source / "simple_200.pkl")]
    hard_routes = load_pickle(source / "routes_possible_test_hard.pkl")
    hard = [target_from_route(route) for route in hard_routes]
    if len(easy) != 200 or len(hard) != 190 or not all(hard):
        raise ValueError("unexpected Easy200 or Hard190 snapshot")
    write_targets(output / "benchmarks" / "easy200.txt", easy)
    write_targets(output / "benchmarks" / "hard190.txt", hard)
    shutil.copy2(
        source / "pistachio_reachable_targets.txt",
        output / "benchmarks" / "pistachio_reach.txt",
    )
    shutil.copy2(
        source / "pistachio_hard_targets.txt",
        output / "benchmarks" / "pistachio_hard.txt",
    )
    shutil.copy2(
        source / "idx2template_retro.json",
        output / "templates" / "idx2template_retro.json",
    )
    # StockCatalog loads this public Syntheseus inventory directly when the
    # optional data dependencies are installed.
    shutil.copy2(source / "inventory.pkl", output / "stock" / "inventory.pkl")

    reaction_db: dict[str, list[str]] = defaultdict(list)
    seen_targets: set[str] = set()
    route_output = output / "routes" / "route_corpus.jsonl"
    with route_output.open("w", encoding="utf-8") as handle:
        for split in ("routes_train.pkl", "routes_val.pkl", "routes_test.pkl"):
            for route in load_pickle(source / split):
                target = target_from_route(route)
                if not target:
                    continue
                for reaction in route:
                    if not isinstance(reaction, str) or ">>" not in reaction:
                        continue
                    product = reaction.split(">>", 1)[0]
                    if reaction not in reaction_db[product]:
                        reaction_db[product].append(reaction)
                if target in seen_targets:
                    continue
                seen_targets.add(target)
                handle.write(
                    json.dumps({"target": target, "route": route}, sort_keys=True)
                    + "\n"
                )

    (output / "reactions" / "all_reactions.json").write_text(
        json.dumps(reaction_db, sort_keys=True),
        encoding="utf-8",
    )
    print(
        f"prepared {len(seen_targets)} target-deduplicated route demonstrations "
        f"and {len(reaction_db)} reaction products"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
