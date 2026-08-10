"""Tests for joint fuel/degradation estimation.

Synthetic races with a known fuel coefficient, so the estimator can be checked against
ground truth rather than against itself.
"""

import numpy as np
import pytest

from ai_race_engineer.models.fuel import DEFAULT_FUEL_EFFECT_S_PER_KG
from ai_race_engineer.models.fuel_effect import (
    MAX_PLAUSIBLE_S_PER_KG,
    estimate_fuel_effect,
)


def synthetic_race(
    stints: list[tuple[str, int]],
    true_k: float = 0.030,
    base: dict[str, float] | None = None,
    deg: dict[str, float] | None = None,
    start_fuel: float = 110.0,
    noise: float = 0.0,
    seed: int = 0,
):
    """Build a race where the fuel coefficient is known exactly.

    Args:
        stints: [(compound, n_laps), ...] in race order.
    """
    base = base or {"MEDIUM": 90.0, "HARD": 90.5, "SOFT": 89.4}
    deg = deg or {"MEDIUM": 0.10, "HARD": 0.06, "SOFT": 0.18}
    rng = np.random.default_rng(seed)

    total = sum(n for _, n in stints)
    consumption = start_fuel / total

    times, ages, fuel, compounds = [], [], [], []
    lap = 0
    for compound, n in stints:
        for age in range(n):
            lap += 1
            remaining = max(start_fuel - consumption * lap, 0.0)
            times.append(
                base[compound] + deg[compound] * age + true_k * remaining + rng.normal(0, noise)
            )
            ages.append(float(age))
            fuel.append(remaining)
            compounds.append(compound)

    return np.array(times), np.array(ages), np.array(fuel), compounds


def test_recovers_a_known_fuel_coefficient():
    """Two compounds, one repeated — the reset makes fuel identifiable."""
    times, ages, fuel, compounds = synthetic_race(
        [("MEDIUM", 20), ("HARD", 25), ("MEDIUM", 20)], true_k=0.030
    )
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert est.estimated
    assert est.s_per_kg == pytest.approx(0.030, abs=0.003)
    assert est.r_squared > 0.95


def test_recovers_a_low_fuel_coefficient():
    times, ages, fuel, compounds = synthetic_race(
        [("MEDIUM", 20), ("HARD", 25), ("MEDIUM", 20)], true_k=0.015
    )
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert est.estimated
    assert est.s_per_kg == pytest.approx(0.015, abs=0.003)


def test_tolerates_realistic_noise():
    times, ages, fuel, compounds = synthetic_race(
        [("MEDIUM", 22), ("HARD", 26), ("MEDIUM", 18)], true_k=0.030, noise=0.15, seed=7
    )
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert est.estimated
    assert est.s_per_kg == pytest.approx(0.030, abs=0.010)


def test_falls_back_on_a_single_compound():
    """One compound throughout: fuel and wear are perfectly confounded."""
    times, ages, fuel, compounds = synthetic_race([("MEDIUM", 40)])
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert not est.estimated
    assert est.s_per_kg == DEFAULT_FUEL_EFFECT_S_PER_KG
    assert "compound" in est.note


def test_falls_back_on_too_few_laps():
    times, ages, fuel, compounds = synthetic_race([("MEDIUM", 5), ("HARD", 5)])
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert not est.estimated
    assert "clean laps" in est.note


def test_falls_back_when_no_compound_repeats():
    """MEDIUM then HARD, one stint each: the compound intercepts absorb the reset,
    so nothing identifies fuel. This is the real Leclerc-at-Monza case."""
    times, ages, fuel, compounds = synthetic_race([("MEDIUM", 15), ("HARD", 38)])
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert not est.estimated
    assert est.s_per_kg == DEFAULT_FUEL_EFFECT_S_PER_KG


def test_rejects_an_implausible_estimate():
    """A wildly wrong coefficient must be refused, not reported."""
    times, ages, fuel, compounds = synthetic_race(
        [("MEDIUM", 20), ("HARD", 25), ("MEDIUM", 20)],
        true_k=MAX_PLAUSIBLE_S_PER_KG * 3,
    )
    est = estimate_fuel_effect(times, ages, fuel, compounds)

    assert not est.estimated
    assert "plausible range" in est.note


def test_label_distinguishes_fitted_from_default():
    est = estimate_fuel_effect(*synthetic_race([("MEDIUM", 20), ("HARD", 25), ("MEDIUM", 20)]))
    assert "fitted" in est.label

    fallback = estimate_fuel_effect(*synthetic_race([("MEDIUM", 40)]))
    assert "default" in fallback.label
