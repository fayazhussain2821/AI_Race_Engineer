"""Deterministic performance models. No LLM, no network, fully unit-testable."""

from ai_race_engineer.models.fuel import fuel_corrected_lap_time, fuel_correction_delta
from ai_race_engineer.models.pitstop import (
    UndercutResult,
    optimal_stop_lap,
    undercut_delta,
)
from ai_race_engineer.models.tyre import (
    DegradationFit,
    compound_crossover_lap,
    fit_degradation,
)

__all__ = [
    "DegradationFit",
    "UndercutResult",
    "compound_crossover_lap",
    "fit_degradation",
    "fuel_corrected_lap_time",
    "fuel_correction_delta",
    "optimal_stop_lap",
    "undercut_delta",
]
