import json

import pytest

from mapf_warehouse.probabilistic import HMMModel, load_hmm_model


def test_load_hmm_model_ignores_training_metadata(tmp_path):
    expected = HMMModel()
    data = {
        "hidden_states": expected.hidden_states,
        "observations": expected.observations,
        "initial": expected.initial,
        "transition": expected.transition,
        "emission": expected.emission,
        "training": {"selected_restart": 2},
    }
    path = tmp_path / "learned_model.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert load_hmm_model(path) == expected


def test_load_hmm_model_rejects_missing_fields(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"hidden_states": ["FREE"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing fields"):
        load_hmm_model(path)
