# Compact result evidence

This directory contains the smallest result records needed to audit the paper's
reported values without distributing prompt histories or raw service logs.

- `main/`: three final-output JSONL files for each benchmark. Each record keeps
  the target, success outcome, final accepted route when available, and compact
  usage fields. The adjacent summary gives counts and a content checksum.
- `ablations/`: per-target outcomes for one-shot RAG, leaf-completion-only,
  revision-only, and no-retrieval conditions on Hard190.
- `generators/`: per-target Hard190 outcomes for the generator sweep.
- `blind_eval/`: blinded comparison items, a source-only answer key, final
  judgments without evaluator reasoning, and the aggregate result.
- `chemcensor_*`: exported ChemCensor step scores and aggregates.
- `reported_results.json`: compact aggregates for sensitivity, bounded scaling,
  repair-state transitions, matched route-quality comparisons, and cost.
- `statistical_tests.json`: exact paired tests regenerated from the included
  per-target records.
- `table_map.json`: maps each paper result family to its evidence and analysis
  entry point.

Run the integrity checks from the artifact root:

```bash
python scripts/reproduce_reported_results.py
python scripts/run_statistical_tests.py --output results/statistical_tests.json
```

JSONL route records use `target`, `solved`, and `final_tree`. Compact outcome
records may omit `final_tree`; they are intended for success-rate and paired
outcome audits only.
