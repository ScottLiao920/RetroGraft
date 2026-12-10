import pickle

from retrograft.chemistry import StockCatalog
from retrograft.verifier import RouteVerifier


class PickleMolecule:
    def __init__(self, smiles):
        self.smiles = smiles


class PickleInventory:
    def __init__(self):
        self._mol_set = {PickleMolecule("CCO"), PickleMolecule("CCN")}


class FakeReactionChecker:
    def __init__(self, valid):
        self.valid = valid

    def is_valid(self, product, reactants):
        return (product, tuple(sorted(reactants))) in self.valid


def route():
    return {
        "molecule": "CCO",
        "children": [
            {"molecule": "CC", "children": []},
            {"molecule": "O", "children": []},
        ],
    }


def test_accepts_connected_grounded_stock_complete_route():
    checker = FakeReactionChecker({("CCO", ("CC", "O"))})
    verifier = RouteVerifier(checker, StockCatalog(["CC", "O"]))
    result = verifier.verify(route(), "CCO")
    assert result.accepted
    assert result.valid_step_count == 1


def test_reports_reaction_and_stock_failures_separately():
    verifier = RouteVerifier(FakeReactionChecker(set()), StockCatalog(["O"]))
    result = verifier.verify(route(), "CCO")
    assert not result.accepted
    assert result.has_reaction_failure
    assert "nonstock_leaf:CC" in result.route_failures


def test_root_must_match_target():
    checker = FakeReactionChecker({("CCO", ("CC", "O"))})
    verifier = RouteVerifier(checker, StockCatalog(["CC", "O"]))
    result = verifier.verify(route(), "CCN")
    assert not result.accepted
    assert "root_mismatch" in result.route_failures


def test_stock_catalog_loads_inventory_like_pickle(tmp_path):
    source = tmp_path / "inventory.pkl"
    with source.open("wb") as handle:
        pickle.dump(PickleInventory(), handle)

    stock = StockCatalog.from_path(source)
    assert stock.is_purchasable("CCO")
    assert stock.is_purchasable("CCN")


class ModeAwareReactionChecker:
    def __init__(self, modes):
        self.modes = modes

    def match_mode(self, product, reactants):
        return self.modes.get((product, tuple(sorted(reactants))), "invalid")

    def is_valid(self, product, reactants):
        return self.match_mode(product, reactants) != "invalid"


def test_verifier_tracks_exact_and_fallback_match_modes():
    tree = {
        "molecule": "CCO",
        "children": [
            {
                "molecule": "CO",
                "children": [
                    {"molecule": "C", "children": []},
                    {"molecule": "O", "children": []},
                ],
            }
        ],
    }
    checker = ModeAwareReactionChecker(
        {
            ("CCO", ("CO",)): "exact",
            ("CO", ("C", "O")): "fallback",
        }
    )
    verifier = RouteVerifier(checker, StockCatalog(["C", "O"]))
    result = verifier.verify(tree, "CCO")
    assert result.accepted
    assert [step.match_mode for step in result.steps] == ["exact", "fallback"]
    assert result.exact_match_step_count == 1
    assert result.fallback_match_step_count == 1
