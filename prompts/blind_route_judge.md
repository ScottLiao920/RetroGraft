# Blinded Route Plausibility Evaluation

Evaluate the supplied retrosynthesis routes without attempting to identify their
source. Reactions are written in retrosynthetic direction as
`product>>reactant.reactant`.

For each route:

1. assess route-level chemical plausibility;
2. flag major reaction incompatibilities;
3. flag terminal molecules that appear unlikely to be purchasable;
4. state the main strengths and weaknesses.

Then return the preferred route label. Use `tie` when no route is clearly
preferable and `neither` when every route has a serious route-level problem.
Do not reward shorter routes when they contain less plausible disconnections.

Return JSON only:

```json
{
  "item_id": "...",
  "route_evaluations": [
    {
      "route_id": "A",
      "major_incompatibilities": [],
      "questionable_terminals": [],
      "strengths": [],
      "weaknesses": []
    }
  ],
  "preference": "A",
  "confidence": "low",
  "rationale": "..."
}
```

