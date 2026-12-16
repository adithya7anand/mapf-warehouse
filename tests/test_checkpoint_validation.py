"""Reject corrupt neural weights before applying any part of a network."""

import numpy as np
import pytest

from mapf_warehouse.assignment import DQNAgent, ResidualDQNAgent


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_network_load_rejects_nonfinite_weights_atomically(version, bad_value):
    network = (DQNAgent(hidden_size=4, seed=7).online_candidate if version == 1
               else ResidualDQNAgent(hidden_size=4, seed=7).online)
    before = network.state()
    incoming = {key: value + 1 for key, value in before.items()}
    incoming[next(reversed(incoming))][...] = bad_value
    with pytest.raises(ValueError, match="checkpoint values must be finite"):
        network.load_state(incoming)
    for key, value in network.state().items():
        np.testing.assert_array_equal(value, before[key])
