from retrograft.chemistry import StockCatalog
from retrograft.hints import HintProvider, ReactionDatabase
from retrograft.llm import UsageRecord
from retrograft.planner import PlannerConfig, RetroGraftPlanner
from retrograft.retrieval import NullRetriever
from retrograft.verifier import RouteVerifier


class FakeReactionChecker:
    def is_valid(self, product, reactants):
        valid = {
            ("CCO", ("CO",)),
            ("CO", ("C", "O")),
        }
        return (product, tuple(sorted(reactants))) in valid


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.usages = []
        self.message_counts = []

    def complete(self, messages):
        self.message_counts.append(len(messages))
        self.usages.append(UsageRecord(model="fake", total_tokens=1))
        return self.responses.pop(0)


INITIAL_NONSTOCK = """
<route>{"molecule":"CCO","children":[
  {"molecule":"CO","children":[]}
]}</route>
"""

SUBROUTE = """
<route>{"molecule":"CO","children":[
  {"molecule":"C","children":[]},
  {"molecule":"O","children":[]}
]}</route>
"""


def build_planner(max_depth):
    verifier = RouteVerifier(
        FakeReactionChecker(),
        StockCatalog(["C", "O"]),
    )
    retriever = NullRetriever()
    hints = HintProvider(
        verifier,
        reaction_db=ReactionDatabase(),
        retriever=retriever,
    )
    client = FakeClient([INITIAL_NONSTOCK, SUBROUTE])
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=retriever,
        config=PlannerConfig(
            top_level_budget=1,
            recursive_budget=1,
            max_depth=max_depth,
            retrieved_routes=0,
        ),
    )
    return planner


def test_recursive_leaf_completion_grafts_verified_subroute():
    result = build_planner(max_depth=1).plan("CCO")
    assert result["solved"]
    assert len(result["usage"]) == 2
    first_event = result["attempts"][0]["trace"][0]
    assert first_event["candidate_tree"]["molecule"] == "CCO"
    completed_leaf = result["final_tree"]["children"][0]
    assert [child["molecule"] for child in completed_leaf["children"]] == [
        "C",
        "O",
    ]


def test_revision_only_control_leaves_nonstock_route_unsolved():
    planner = build_planner(max_depth=0)
    result = planner.plan("CCO")
    assert not result["solved"]
    assert len(result["usage"]) == 1


def test_database_fast_path_adds_no_extra_llm_call():
    verifier = RouteVerifier(
        FakeReactionChecker(),
        StockCatalog(["C", "O"]),
    )
    client = FakeClient([INITIAL_NONSTOCK])
    hints = HintProvider(
        verifier,
        reaction_db=ReactionDatabase({"CO": ["C.O"]}),
        retriever=NullRetriever(),
    )
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=NullRetriever(),
        config=PlannerConfig(
            top_level_budget=1,
            recursive_budget=1,
            max_depth=1,
            retrieved_routes=0,
        ),
    )
    result = planner.plan("CCO")
    assert result["solved"]
    assert len(result["usage"]) == 1


def test_history_reset_does_not_replenish_revision_budget():
    invalid = '<route>{"molecule":"CCO","children":[]}</route>'
    verifier = RouteVerifier(FakeReactionChecker(), StockCatalog(["C", "O"]))
    client = FakeClient([invalid] * 4)
    hints = HintProvider(verifier, retriever=NullRetriever())
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=NullRetriever(),
        config=PlannerConfig(
            top_level_budget=4,
            recursive_budget=1,
            max_depth=0,
            stall_window=1,
            retrieved_routes=0,
        ),
    )
    result = planner.plan("CCO")
    assert not result["solved"]
    assert len(result["usage"]) == 4
    assert 1 in client.message_counts[1:]


class TokenClient:
    def __init__(self, responses, tokens_per_call):
        self.responses = list(responses)
        self.tokens_per_call = list(tokens_per_call)
        self.usages = []

    def complete(self, messages):
        tokens = self.tokens_per_call.pop(0)
        self.usages.append(UsageRecord(model="fake", total_tokens=tokens))
        return self.responses.pop(0)


def test_token_budget_cap_stops_before_exceeding_limit():
    verifier = RouteVerifier(FakeReactionChecker(), StockCatalog(["C", "O"]))
    client = TokenClient([INITIAL_NONSTOCK, SUBROUTE], [60, 60])
    hints = HintProvider(verifier, retriever=NullRetriever())
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=NullRetriever(),
        config=PlannerConfig(
            top_level_budget=3,
            recursive_budget=1,
            max_depth=1,
            retrieved_routes=0,
            max_total_tokens=60,
        ),
    )
    result = planner.plan("CCO")
    assert not result["solved"]
    assert result["stop_reason"] == "token_budget_exhausted"
    assert result["total_tokens"] == 60
    assert len(result["usage"]) == 1


def test_over_budget_call_is_not_accepted():
    solved_route = """
    <route>{"molecule":"CCO","children":[
      {"molecule":"CO","children":[
        {"molecule":"C","children":[]},
        {"molecule":"O","children":[]}
      ]}
    ]}</route>
    """
    verifier = RouteVerifier(FakeReactionChecker(), StockCatalog(["C", "O"]))
    client = TokenClient([solved_route], [120])
    hints = HintProvider(verifier, retriever=NullRetriever())
    planner = RetroGraftPlanner(
        verifier,
        client,
        hints,
        retriever=NullRetriever(),
        config=PlannerConfig(
            top_level_budget=1,
            recursive_budget=1,
            max_depth=0,
            retrieved_routes=0,
            max_total_tokens=100,
        ),
    )
    result = planner.plan("CCO")
    assert not result["solved"]
    assert result["stop_reason"] == "token_budget_exhausted"
    assert result["total_tokens"] == 120


def test_retention_mode_highest_prog_preserves_better_candidate_for_grafting():
    ungrounded = """
    <route>{"molecule":"CCO","children":[
      {"molecule":"CC","children":[]}
    ]}</route>
    """

    def make_planner(retention_mode):
        verifier = RouteVerifier(FakeReactionChecker(), StockCatalog(["C", "O"]))
        client = FakeClient([INITIAL_NONSTOCK, ungrounded, SUBROUTE])
        hints = HintProvider(verifier, retriever=NullRetriever())
        return RetroGraftPlanner(
            verifier,
            client,
            hints,
            retriever=NullRetriever(),
            config=PlannerConfig(
                top_level_budget=2,
                recursive_budget=1,
                max_depth=1,
                retrieved_routes=0,
                retention_mode=retention_mode,
            ),
        )

    latest_result = make_planner("latest").plan("CCO")
    assert not latest_result["solved"]

    best_result = make_planner("highest_prog").plan("CCO")
    assert best_result["solved"]
    assert [
        c["molecule"] for c in best_result["final_tree"]["children"][0]["children"]
    ] == ["C", "O"]


def test_cli_parser_accepts_token_cap_and_retention():
    from retrograft.cli import build_parser

    args = build_parser().parse_args(
        [
            "--targets",
            "t.txt",
            "--output",
            "out.jsonl",
            "--templates",
            "tpl.json",
            "--template-fingerprints",
            "fp.pkl",
            "--stock",
            "stock.pkl",
            "--model",
            "deepseek-v4-flash",
            "--max-total-tokens",
            "50000",
            "--retention",
            "highest_prog",
        ]
    )
    assert args.max_total_tokens == 50000
    assert args.retention == "highest_prog"
