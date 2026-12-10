import json

from retrograft.io import load_targets


def test_loads_jsonl_targets(tmp_path):
    path = tmp_path / "targets.jsonl"
    path.write_text(
        json.dumps({"target": "CCO"}) + "\n" + json.dumps({"target": "CCN"}) + "\n"
    )
    assert load_targets(path) == ["CCO", "CCN"]


def test_loads_tuple_formatted_text_targets(tmp_path):
    path = tmp_path / "targets.txt"
    path.write_text("('CCO', 'metadata')\nCCN\n")
    assert load_targets(path) == ["CCO", "CCN"]
