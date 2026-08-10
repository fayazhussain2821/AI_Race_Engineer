import numpy as np
import pytest

from ai_race_engineer.models.tyre import (
    DegradationFit,
    compound_crossover_lap,
    fit_degradation,
)


def test_fit_recovers_known_linear_degradation():
    """A clean synthetic stint should recover its own parameters."""
    ages = np.arange(0, 20)
    times = 90.0 + 0.08 * ages  # 90 s base, 0.08 s/lap degradation

    fit = fit_degradation(ages, times)

    assert fit.base_pace_s == pytest.approx(90.0, abs=1e-6)
    assert fit.deg_rate_s_per_lap == pytest.approx(0.08, abs=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)
    assert fit.n_laps == 20


def test_fit_is_robust_to_noise():
    rng = np.random.default_rng(42)
    ages = np.arange(0, 25)
    times = 90.0 + 0.08 * ages + rng.normal(0, 0.05, len(ages))

    fit = fit_degradation(ages, times)

    assert fit.deg_rate_s_per_lap == pytest.approx(0.08, abs=0.02)
    assert fit.r_squared > 0.8


def test_fit_rejects_too_few_laps():
    with pytest.raises(ValueError, match="at least 5 clean laps"):
        fit_degradation([0, 1, 2], [90.0, 90.1, 90.2])


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        fit_degradation([0, 1, 2, 3, 4], [90.0, 90.1])


def test_predicted_lap_time_grows_with_tyre_age():
    fit = DegradationFit(90.0, 0.08, 0.0, 1.0, 20)
    assert fit.predicted_lap_time(10) == pytest.approx(90.8)
    assert fit.predicted_lap_time(0) < fit.predicted_lap_time(20)


def test_cumulative_time_sums_the_stint():
    fit = DegradationFit(90.0, 0.1, 0.0, 1.0, 20)
    # laps at ages 0,1,2 -> 90.0 + 90.1 + 90.2
    assert fit.cumulative_time(3) == pytest.approx(270.3)


def test_crossover_favours_the_durable_compound_eventually():
    soft = DegradationFit(89.0, 0.15, 0.0, 1.0, 20)  # quicker, degrades hard
    hard = DegradationFit(90.0, 0.04, 0.0, 1.0, 20)  # slower, lasts

    crossover = compound_crossover_lap(soft, hard)

    assert crossover is not None
    assert 5 < crossover < 40
    # Sanity: past the crossover the hard really is cumulatively quicker.
    assert hard.cumulative_time(crossover) < soft.cumulative_time(crossover)


def test_no_crossover_when_one_compound_dominates():
    better = DegradationFit(89.0, 0.04, 0.0, 1.0, 20)
    worse = DegradationFit(91.0, 0.10, 0.0, 1.0, 20)

    assert compound_crossover_lap(better, worse, max_laps=60) is None
