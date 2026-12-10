# Codebase Manifest

## Method and evaluation code

| Paper component | Implementation |
|---|---|
| Complete-route revision, reset, token cap, retention (`latest` / `highest_prog`), and recursive grafting | `src/retrograft/planner.py` |
| Reaction (`exact` / `fallback`), structure, and stock verification | `src/retrograft/verifier.py`, `src/retrograft/chemistry.py` |
| Similar-route demonstrations and repair hints | `src/retrograft/retrieval.py`, `src/retrograft/hints.py` |
| Generator interface and CLI runner (`--max-total-tokens`, `--retention`) | `src/retrograft/llm.py`, `src/retrograft/cli.py` |
| Public snapshot retrieval and conversion | `scripts/fetch_public_data.py`, `scripts/prepare_public_data.py` |
| Cache and route-index construction | `scripts/build_caches.py`, `scripts/build_route_index.py` |
| Success, usage, scaling, and route analyses | `scripts/aggregate_results.py`, `scripts/merge_results.py`, `scripts/analyze_routes.py` |
| Target-level and four-level retrieval leakage / overlap audits | `scripts/analyze_retrieval_overlap.py`, `scripts/analyze_target_overlap.py`, `scripts/audit_search_candidates.py` |
| Forward-model and ChemCensor evaluation | `scripts/evaluate_forward_models.py`, `scripts/evaluate_chemcensor.py` |
| Blinded three-way route comparison | `scripts/prepare_blind_eval.py`, `scripts/summarize_blind_eval.py` |
| Search baseline wrappers | `third_party_wrappers/syntheseus/` |
| Automated unit tests | `tests/` |

## Configuration and evidence

| Content | Location |
|---|---|
| Effective benchmark, ablation, and equal-token control settings | `configs/experiments.json` |
| Hyperparameter-development record | `configs/hyperparameter_development.json` |
| Pinned public-data source and checksums | `data/sources.json` |
| Reference hardware and package versions | `environment/hardware.md` |
| Compact final outputs for the three main runs | `results/main/` |
| Compact ablation and generator outcomes | `results/ablations/`, `results/generators/` |
| Blinded items, answer key, decisions, and aggregate | `results/blind_eval/` |
| ChemCensor exports | `results/chemcensor_*` |
| Reported aggregate values (Tables 1--11 & Appendices A--E) | `results/reported_results.json` |
| Machine-readable table/claim map | `results/table_map.json` |
