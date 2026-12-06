"""Fresh-tyre model from the field's laps. Synthetic, no FastF1."""

import numpy as np
import pytest

from ai_race_engineer.models.field import fresh_fit_for, pooled_compound_fit


def _field(bases, slope, n=12, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    drivers, ages, times = [], [], []
    for name, base in bases.items():
        a = np.arange(1, n + 1, dtype=float)
        drivers += [name] * n
        ages += list(a)
        times += list(base + slope * a + rng.normal(0, noise, n))
    return drivers, np.array(ages), np.array(times)


def test_shared_slope_is_recovered_despite_very_different_cars():
    """Cars seconds apart must not bias the slope: it is fitted within each driver."""
    drivers, ages, times = _field({"VER": 66.0, "SAR": 68.5, "HAM": 66.8}, slope=0.08)
    fit = pooled_compound_fit(drivers, ages, times, "HARD")

    assert fit.deg_rate_s_per_lap == pytest.approx(0.08)
    assert fit.driver_bases["SAR"] == pytest.approx(68.5)
    assert fit.mean_base_s == pytest.approx((66.0 + 68.5 + 66.8) / 3)


def test_pooling_many_drivers_narrows_the_interval():
    one = pooled_compound_fit(*_field({"A": 66.0}, 0.08, noise=0.2, seed=1), "HARD")
    many = pooled_compound_fit(
        *_field({k: 66.0 + i for i, k in enumerate("ABCDEF")}, 0.08, noise=0.2, seed=1), "HARD"
    )
    assert many.deg_ci95_s_per_lap < one.deg_ci95_s_per_lap


def test_no_slope_without_enough_laps():
    assert (
        pooled_compound_fit(["A", "A"], np.array([1.0, 2.0]), np.array([66.0, 66.1]), "H") is None
    )


def test_our_offset_is_carried_to_the_new_compound():
    """Two tenths quicker than the others on MEDIUM -> two tenths quicker than average on HARD."""
    current = pooled_compound_fit(*_field({"VER": 65.8, "NOR": 66.0, "LEC": 66.0}, 0.12), "MEDIUM")
    target = pooled_compound_fit(*_field({"HAM": 66.9, "RUS": 67.1}, 0.07), "HARD")

    fresh = fresh_fit_for("VER", current_base_s=65.8, current=current, target=target)

    assert fresh.base_pace_s == pytest.approx(67.0 - 0.2)
    assert fresh.deg_rate_s_per_lap == pytest.approx(0.07)
