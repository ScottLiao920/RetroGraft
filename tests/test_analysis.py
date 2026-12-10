import importlib.util
from pathlib import Path


SCRIPT_DIR = Path(__file__).parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_stage_flow_partitions_grounded_stock_incomplete_target_runs():
    analysis = load_script("analyze_routes")
    grounded = {
        "stage": "revision",
        "parsed": True,
        "reaction_failure": False,
        "nonstock_leaves": 1,
        "accepted": False,
    }
    rows = [
        {
            "attempts": [
                {
                    "trace": [
                        grounded,
                        {"stage": "revision", "accepted": True},
                    ]
                }
            ]
        },
        {
            "attempts": [
                {
                    "trace": [
                        grounded,
                        {"stage": "leaf_gate", "entered": True},
                        {"stage": "final_verification", "accepted": True},
                    ]
                }
            ]
        },
        {
            "attempts": [
                {
                    "trace": [
                        grounded,
                        {"stage": "leaf_gate", "entered": False},
                    ]
                }
            ]
        },
        {
            "attempts": [
                {"trace": [{"stage": "revision", "accepted": True}]}
            ]
        },
    ]

    flow = analysis.stage_flow(rows)
    assert flow == {
        "target_runs": 4,
        "grounded_stock_incomplete": 3,
        "resolved_by_route_revision": 1,
        "not_gate_eligible_at_budget_end": 1,
        "persisted_to_leaf_gate": 1,
        "recovered_by_verified_graft": 1,
    }


def test_usage_summary_matches_per_solved_target_aggregation():
    aggregate = load_script("aggregate_results")
    rows = [
        {
            "usage": [
                {"prompt_tokens": 100, "completion_tokens": 50},
                {"prompt_tokens": 200, "completion_tokens": 100},
            ]
        },
        {"usage": [{"prompt_tokens": 300, "completion_tokens": 150}]},
    ]
    report = aggregate.summarize_usage(rows, input_price=0.15, output_price=0.28)
    assert report["calls_median"] == 1.5
    assert report["calls_mean"] == 1.5
    assert report["tokens_mean"] == 450
    assert report["cost_mean"] == 300 * 0.15 / 1_000_000 + 150 * 0.28 / 1_000_000


def test_target_overlap_partitions_matched_targets():
    overlap = load_script("analyze_target_overlap")
    report = overlap.summarize(
        {"a": True, "b": True, "c": False, "left-unmatched": True},
        {"a": True, "b": False, "c": True, "right-unmatched": True},
    )
    assert report["matched_targets"] == 3
    assert report["both"] == 1
    assert report["left_only"] == 1
    assert report["right_only"] == 1
    assert report["neither"] == 0


def test_chemcensor_summary_reports_exact_precedent_rate():
    chemcensor = load_script("evaluate_chemcensor")
    report = chemcensor.summarize([5.0, 5.0, 3.0, 0.0])
    assert report["score_5_count"] == 2
    assert report["score_5_rate"] == 0.5


def test_four_level_leakage_metrics():
    overlap = load_script("analyze_retrieval_overlap")
    corpus = [
        {
            "molecule": "c1ccccc1CCO",
            "children": [
                {"molecule": "c1ccccc1CBr", "children": []},
                {"molecule": "O", "children": []},
            ],
        }
    ]
    solved_exact = [
        {
            "molecule": "c1ccccc1CCO",
            "children": [
                {"molecule": "c1ccccc1CBr", "children": []},
                {"molecule": "O", "children": []},
            ],
        }
    ]
    report_exact = overlap.compute_four_level_leakage(solved_exact, corpus)
    assert report_exact["scaffold_match_pct"] == 100.0
    assert report_exact["reaction_overlap_pct"] == 100.0
    assert report_exact["single_route_full_coverage_pct"] == 100.0

    solved_novel = [
        {
            "molecule": "c1ccccc1CCN",
            "children": [
                {
                    "molecule": "c1ccccc1CBr",
                    "children": [
                        {"molecule": "c1ccccc1C", "children": []},
                        {"molecule": "Br", "children": []},
                    ],
                },
                {"molecule": "N", "children": []},
            ],
        }
    ]
    report_novel = overlap.compute_four_level_leakage(solved_novel, corpus)
    assert report_novel["scaffold_match_pct"] == 100.0
    assert report_novel["reaction_overlap_pct"] == 0.0
    assert report_novel["intermediate_overlap_pct"] == 100.0
    assert report_novel["single_route_full_coverage_pct"] == 0.0
