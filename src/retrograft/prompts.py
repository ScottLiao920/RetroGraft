"""Prompts used by complete-route generation and revision."""

from __future__ import annotations

from typing import Sequence


def initial_route_prompt(
    target: str,
    demonstrations: Sequence[dict[str, str]],
) -> str:
    examples = ""
    if demonstrations:
        rendered = []
        for index, example in enumerate(demonstrations, start=1):
            rendered.append(
                f"DEMONSTRATION {index}\n"
                f"target: {example['product']}\n"
                f"route: {example['route']}"
            )
        examples = "\n\nSimilar-target route demonstrations:\n" + "\n\n".join(rendered)

    return f"""Generate a complete retrosynthesis route for the target below.

target: {target}
{examples}

Requirements:
1. The canonical root molecule must equal the target.
2. Return a connected tree; each internal molecule has its precursor molecules as children.
3. Every product-reactant step must pass the provided reaction-validity check.
4. Do not use self-loops or duplicate steps.
5. Use parseable SMILES.
6. Every leaf must be a purchasable starting material.

Return exactly one JSON tree inside <route> and </route> tags:
<route>{{
  "molecule": "<target SMILES>",
  "children": [
    {{"molecule": "<reactant SMILES>", "children": []}}
  ]
}}</route>
"""


def revision_prompt(feedback: str) -> str:
    return (
        feedback + "\n\nRevise the complete route and return the corrected JSON tree "
        "inside <route> and </route> tags."
    )
