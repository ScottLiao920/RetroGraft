# Public data preparation

The benchmark targets, reaction templates, building-block inventory, and route
corpus used by RetroGraft are available in the public benchmark bundle released
with LLM-Syn-Planner. The pinned repository revision, archive URL, archive hash,
per-file SHA-256 checksums, and record counts are recorded in `sources.json`.

Download and verify the snapshot:

```bash
python scripts/fetch_public_data.py --output downloads/llm_syn_planner
```

Convert the verified bundle into the artifact's input layout:

```bash
python scripts/prepare_public_data.py \
  --source downloads/llm_syn_planner/dataset \
  --output data/prepared
```

This creates:

```text
data/prepared/
  benchmarks/
    easy200.txt
    hard190.txt
    pistachio_reach.txt
    pistachio_hard.txt
  templates/
    idx2template_retro.json
  stock/
    inventory.pkl
  reactions/
    all_reactions.json
  routes/
    route_corpus.jsonl
```

Benchmark files contain one target SMILES per line; tuple-formatted public
target files are also accepted by the runner. `idx2template_retro.json` maps
template identifiers to reaction SMARTS. `inventory.pkl` is the public frozen
Syntheseus inventory and can be read directly by `StockCatalog.from_path`.
`all_reactions.json` maps products to retrosynthetic reactions in
`product>>reactants` order. The route corpus has one target-deduplicated JSON
record per line:

```json
{"target": "canonical target SMILES", "route": ["product>>reactants"]}
```

Build the derived verifier and retrieval caches after conversion:

```bash
python scripts/build_caches.py \
  --reaction-json data/prepared/reactions/all_reactions.json \
  --reaction-cache data/prepared/cache/reaction_database.pkl \
  --templates data/prepared/templates/idx2template_retro.json \
  --template-fingerprints data/prepared/cache/template_fingerprints.pkl

python scripts/build_route_index.py \
  --routes data/prepared/routes/route_corpus.jsonl \
  --output data/prepared/cache/route_index
```

Only load pickle and FAISS files obtained from the pinned snapshot or generated
locally from it. External route files used for comparisons are normalized to
JSONL records containing `target`, `solved`, and either `final_tree` or
`reaction_smiles`. Search-candidate audits additionally accept an `expansions`
list with a product and ranked precursor candidates for each expansion.
