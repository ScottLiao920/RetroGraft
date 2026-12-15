# RetroGraft (AAAI 2027)

Official implementation for **Verifier-Guided Multi-Scale Repair for LLM-Based Retrosynthesis Planning** (AAAI 2027 Main Technical Track).

**Authors:** Chang Liao, Yiping Ke, Ying Wei

**Extended Paper (Main Paper + Appendices A–E):** [arXiv:2612.17986](https://arxiv.org/abs/2612.17986) | [extended.pdf](extended.pdf)

RetroGraft builds on verifier-separated failure modes with a budgeted, verifier-gated multi-scale repair policy over a single route. It first runs bounded complete-route revision (so even template-verified ancestors can change when downstream leaves hit synthetic dead ends); once the revision budget expires, reaction-grounded routes enter recursive leaf completion and graft only verified subroutes.

## Package Structure

- `src/retrograft/planner.py`: `RetroGraftPlanner`, `PlannerConfig` (including `max_total_tokens` and `retention_mode`), and `parse_route`
- `src/retrograft/verifier.py`: `RouteVerifier`, `VerificationResult`, and `StepResult` (`exact` vs. `fallback` reaction match mode)
- `src/retrograft/chemistry.py`: `TemplateReactionChecker`, `StockCatalog`, and `canonicalize_smiles`
- `src/retrograft/retrieval.py`: `FaissRouteRetriever` and `MorganEmbeddings`
- `src/retrograft/hints.py`: `HintProvider`, `ReactionDatabase` (zero-call USPTO fast path), and `LocalRetroClient`
- `src/retrograft/llm.py`: `OpenAICompatibleChatClient`, `CodexExecChatClient`, and `UsageRecord`
- `src/retrograft/cli.py`: `retrograft-run` CLI entry point
- `scripts/`: public data setup, cache/index builders, four-level leakage audit, route/cost analysis, ChemCensor, and blinded evaluation
- `tests/`: unit tests for planner, verifier, I/O, and analysis scripts

See [MANIFEST.md](MANIFEST.md) for the complete mapping from paper tables/sections to code and result files.

## 1. Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[retrieval,analysis,data,test]"
```

The reference environment used Python 3.10.20 with RDKit 2023.9.6, RDChiral 1.1.0, Requests 2.33.1, NumPy 1.26.4, SciPy 1.13.1, `langchain-community` 0.4.1, `langchain-core` 1.3.3, and FAISS 1.13.2.

## 2. Python API Quickstart

```python
from retrograft import (
    FaissRouteRetriever,
    HintProvider,
    OpenAICompatibleChatClient,
    PlannerConfig,
    ReactionDatabase,
    RetroGraftPlanner,
    RouteVerifier,
    StockCatalog,
    TemplateReactionChecker,
)

stock = StockCatalog.from_path("data/prepared/stock/inventory.pkl")
checker = TemplateReactionChecker(
    "data/prepared/templates/idx2template_retro.json",
    "data/prepared/cache/template_fingerprints.pkl",
)
verifier = RouteVerifier(checker, stock)
retriever = FaissRouteRetriever("data/prepared/cache/route_index")
hints = HintProvider(
    verifier,
    reaction_db=ReactionDatabase.from_path("data/prepared/cache/reaction_database.pkl"),
    retriever=retriever,
)
client = OpenAICompatibleChatClient(
    base_url="https://api.example.com/v1/chat/completions",
    api_key="YOUR_API_KEY",
    model="deepseek-v4-flash",
    token_parameter="max_tokens",
)
planner = RetroGraftPlanner(
    verifier,
    client,
    hints,
    retriever=retriever,
    config=PlannerConfig(top_level_budget=40, recursive_budget=5, max_depth=2),
)
result = planner.plan("<target SMILES>")
print(result["solved"], result["stop_reason"], result["total_tokens"])
```

## 3. Data Preparation & Caches

Download the pinned public benchmark snapshot, verify SHA-256 checksums, and build caches:

```bash
python scripts/fetch_public_data.py --output downloads/llm_syn_planner
python scripts/prepare_public_data.py \
  --source downloads/llm_syn_planner/dataset \
  --output data/prepared

python scripts/build_caches.py \
  --reaction-json data/prepared/reactions/all_reactions.json \
  --reaction-cache data/prepared/cache/reaction_database.pkl \
  --templates data/prepared/templates/idx2template_retro.json \
  --template-fingerprints data/prepared/cache/template_fingerprints.pkl

python scripts/build_route_index.py \
  --routes data/prepared/routes/route_corpus.jsonl \
  --output data/prepared/cache/route_index
```

See [data/README.md](data/README.md) and `data/sources.json` for checksums and directory layout.

## 4. Running Benchmarks & Controls

Configure credentials via environment variables (never commit `.env` or API keys):

```bash
cp .env.example .env
set -a && source .env && set +a
```

### Hard190 Base Protocol (Table 1 & Table 11)

```bash
retrograft-run \
  --targets data/prepared/benchmarks/hard190.txt \
  --output results/hard190/run1.jsonl \
  --templates data/prepared/templates/idx2template_retro.json \
  --template-fingerprints data/prepared/cache/template_fingerprints.pkl \
  --stock data/prepared/stock/inventory.pkl \
  --reaction-db data/prepared/cache/reaction_database.pkl \
  --route-index data/prepared/cache/route_index \
  --model deepseek-v4-flash --token-parameter max_tokens \
  --budget 40 --attempts 1 \
  --recursive-budget 5 --max-depth 2 --stall-window 3 --rag-k 5
```

- **Easy200:** use `easy200.txt` with `--budget 40 --attempts 2`.
- **Pistachio-reach / Pistachio-hard:** use `--budget 15 --attempts 5`.
- **Optional LocalRetro repair hints:** pass `--localretro-url http://127.0.0.1:8004/predict`.
- **Bounded test-time scaling:** select unsolved targets with `scripts/select_unsolved.py`, rerun with `--budget 40 --attempts 5`, and merge with `scripts/merge_results.py`.

### Ablations & Equal-Token Controls (Tables 7, 9, and Appendix C)

| Experiment | CLI flags (relative to Hard190 base) |
|---|---|
| RetroGraft - repair (one-shot RAG) | `--budget 1 --max-depth 0` |
| RetroGraft - route revision (B=1) | `--budget 1 --max-depth 2` |
| RetroGraft - leaf completion (d=0) | `--max-depth 0` |
| RetroGraft - retrieval (k=0) | `--rag-k 0` (omit `--route-index`) |
| Equal-token controls (50k / 100k / 250k / 2M) | `--max-total-tokens 50000` (or `100000`, `250000`, `2000000`) |
| Highest-progress retention control | `--retention highest_prog` |

## 5. Analysis & Reproducibility Verification

Summarize multi-run success, tokens, and costs (including all targets and failures):

```bash
python scripts/aggregate_results.py \
  results/hard190/run1.jsonl results/hard190/run2.jsonl results/hard190/run3.jsonl \
  --output results/hard190/summary.json
```

Run mechanism, four-level leakage, target-overlap, ChemCensor, and blinded judge evaluations:

```bash
python scripts/analyze_routes.py \
  --results results/hard190/run1.jsonl results/hard190/run2.jsonl results/hard190/run3.jsonl \
  --output results/hard190/route_analysis.json

python scripts/analyze_retrieval_overlap.py \
  --targets data/prepared/benchmarks/hard190.txt \
  --corpus data/prepared/routes/route_corpus.jsonl \
  --results results/hard190/run1.jsonl \
  --output results/hard190/retrieval_overlap.json
```

Verify the packaged compact results and unit tests:

```bash
python scripts/reproduce_reported_results.py
python scripts/run_statistical_tests.py --output results/statistical_tests.json
pytest
```

## Citation

```bibtex
@inproceedings{liao2027retrograft,
  title     = {Verifier-Guided Multi-Scale Repair for {LLM}-Based Retrosynthesis Planning},
  author    = {Liao, Chang and Ke, Yiping and Wei, Ying},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
