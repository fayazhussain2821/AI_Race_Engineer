"""Fuel correction.

Lap times fall as fuel burns off — roughly 0.03 s per lap per kg, though the exact
figure is circuit-dependent (a function of how much of the lap is spent accelerating).

This correction matters more than it looks. Uncorrected, the fuel effect can fully mask
tyre degradation, and a naive fit concludes that tyres get *faster* with age.
"""

# Seconds of lap time gained per kg of fuel burned. Calibrate per circuit.
DEFAULT_FUEL_EFFECT_S_PER_KG = 0.030


def fuel_corrected_lap_time(
    lap_time_s: float,
    fuel_remaining_kg: float,
    fuel_effect_s_per_kg: float = DEFAULT_FUEL_EFFECT_S_PER_KG,
) -> float:
    """Normalise a lap time to an empty tank, making laps across a stint comparable.

    A heavy car is slow, so we *subtract* the fuel penalty to recover underlying pace.
    """
    if fuel_remaining_kg < 0:
        raise ValueError("fuel_remaining_kg cannot be negative")
    return lap_time_s - fuel_effect_s_per_kg * fuel_remaining_kg


def fuel_correction_delta(
    laps_apart: int,
    consumption_kg_per_lap: float,
    fuel_effect_s_per_kg: float = DEFAULT_FUEL_EFFECT_S_PER_KG,
) -> float:
    """Lap-time difference attributable purely to fuel burn over ``laps_apart`` laps.

    Useful for comparing two drivers who pitted at different times: some of the gap is
    fuel, not pace.
    """
    return laps_apart * consumption_kg_per_lap * fuel_effect_s_per_kg
