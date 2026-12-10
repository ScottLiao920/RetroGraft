#!/usr/bin/env python3
"""Build a Morgan-fingerprint FAISS index from route-corpus JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrograft.retrieval import build_faiss_route_index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.routes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    build_faiss_route_index(records, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
