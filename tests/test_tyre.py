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


def test_noise_free_fit_has_zero_uncertainty():
    ages = np.arange(0, 20)
    fit = fit_degradation(ages, 90.0 + 0.08 * ages)

    assert fit.deg_std_err_s_per_lap == pytest.approx(0.0, abs=1e-9)
    assert fit.deg_ci95_s_per_lap == pytest.approx(0.0, abs=1e-9)


def test_interval_matches_textbook_formula():
    """SE(slope) = sqrt(residual variance / sum of squared age deviations), times t(0.975, n-2)."""
    from scipy import stats

    rng = np.random.default_rng(7)
    ages = np.arange(0, 15, dtype=float)
    times = 90.0 + 0.1 * ages + rng.normal(0, 0.2, len(ages))
    fit = fit_degradation(ages, times)

    slope, intercept = np.polyfit(ages, times, 1)
    residuals = times - (intercept + slope * ages)
    expected_se = np.sqrt(
        np.sum(residuals**2) / (len(ages) - 2) / np.sum((ages - ages.mean()) ** 2)
    )

    assert fit.deg_std_err_s_per_lap == pytest.approx(expected_se, rel=1e-9)
    assert fit.deg_ci95_s_per_lap == pytest.approx(stats.t.ppf(0.975, 13) * expected_se, rel=1e-9)
    low, high = fit.deg_ci95_range
    assert low < fit.deg_rate_s_per_lap < high


def test_more_laps_narrow_the_interval():
    rng = np.random.default_rng(1)
    short_ages, long_ages = np.arange(6, dtype=float), np.arange(30, dtype=float)
    short = fit_degradation(short_ages, 90 + 0.1 * short_ages + rng.normal(0, 0.2, 6))
    long = fit_degradation(long_ages, 90 + 0.1 * long_ages + rng.normal(0, 0.2, 30))

    assert long.deg_ci95_s_per_lap < short.deg_ci95_s_per_lap


def test_flat_stint_has_low_r_squared_but_a_tight_interval():
    """The case R² got wrong: a genuinely flat stint is a precise result, not noise."""
    rng = np.random.default_rng(3)
    ages = np.arange(0, 25, dtype=float)
    fit = fit_degradation(ages, 80.0 + 0.0 * ages + rng.normal(0, 0.05, len(ages)))

    assert fit.r_squared < 0.5
    assert fit.deg_ci95_s_per_lap < 0.01


def test_quadratic_fit_still_reports_an_interval():
    ages = np.arange(0, 20, dtype=float)
    times = 90.0 + 0.05 * ages + 0.002 * ages**2 + np.random.default_rng(0).normal(0, 0.05, 20)
    fit = fit_degradation(ages, times, quadratic=True)

    assert fit.curvature_s_per_lap2 == pytest.approx(0.002, abs=0.002)
    assert fit.deg_ci95_s_per_lap > 0


def test_fit_rejects_constant_tyre_age():
    with pytest.raises(ValueError, match="do not vary"):
        fit_degradation([5, 5, 5, 5, 5], [90.0, 90.1, 90.0, 90.2, 90.1])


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
