import pytest

from mapf_warehouse.probabilistic.hmm import default_hmm_model
from mapf_warehouse.probabilistic.robustness import with_emission_noise


def test_zero_emission_noise_preserves_original_model():
    model = with_emission_noise(default_hmm_model(), 0.0)

    assert model.emission[0] == pytest.approx((0.85, 0.12, 0.03))
    assert model.emission[1] == pytest.approx((0.15, 0.70, 0.15))


def test_maximum_emission_noise_makes_reports_uniform():
    model = with_emission_noise(default_hmm_model(), 1.0)

    for row in model.emission:
        assert row == pytest.approx((1 / 3, 1 / 3, 1 / 3))


@pytest.mark.parametrize("noise_level", [-0.1, 1.1])
def test_emission_noise_rejects_out_of_range_level(noise_level):
    with pytest.raises(ValueError, match="noise_level"):
        with_emission_noise(default_hmm_model(), noise_level)
