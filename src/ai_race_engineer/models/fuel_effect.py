"""Estimate the fuel effect from a race's own data instead of assuming it.

A car sheds roughly 100 kg of fuel over a race and gets quicker as it does. How much
quicker per kg is circuit-specific: it scales with how much of the lap is spent
accelerating, so a twisty circuit is far more mass-sensitive than a flat-out one.
Using one global constant everywhere is the crudest possible assumption, and at a
low-degradation circuit it can swamp the signal you're trying to measure.

The identification problem
--------------------------
Within a single stint, fuel load and tyre age are both linear in lap number, so they are
perfectly collinear — no regression can separate them.

What breaks the tie is the pit stop. Tyre age **resets** to zero at every stop; fuel does
not. So if the same compound is run at two different points in the race, the difference in
pace at equal tyre age is attributable to fuel. Formally, fit:

    lap_time = base[compound] + deg[compound] · tyre_age + k · fuel_kg

with one intercept and one slope per compound and a single shared ``k``. The compound
intercepts absorb between-compound pace, the slopes absorb degradation, and ``k`` is
identified by the stint resets.

This is the same structure as the state-space treatment in arXiv:2512.00640 (lap time as a
function of fuel mass and latent tyre pace, pit stops as state resets), reduced to ordinary
least squares.
"""

from dataclasses import dataclass

import numpy as np

from ai_race_engineer.models.fuel import DEFAULT_FUEL_EFFECT_S_PER_KG

# Physically credible range for s/lap/kg. Estimates outside this are a sign the fit is
# picking up something other than fuel, and are rejected rather than used.
MIN_PLAUSIBLE_S_PER_KG = 0.010
MAX_PLAUSIBLE_S_PER_KG = 0.080

MIN_LAPS_FOR_ESTIMATE = 20
MIN_STINTS_FOR_ESTIMATE = 2


@dataclass(frozen=True)
class FuelEstimate:
    """An estimated fuel effect, with enough context to judge whether to trust it."""

    s_per_kg: float
    estimated: bool  # False means the default was used
    r_squared: float
    n_laps: int
    n_compounds: int
    note: str

    @property
    def label(self) -> str:
        if not self.estimated:
            return f"{self.s_per_kg:.3f} s/lap/kg (default — {self.note})"
        return f"{self.s_per_kg:.3f} s/lap/kg (fitted, R²={self.r_squared:.2f})"


def _fallback(note: str) -> FuelEstimate:
    return FuelEstimate(
        s_per_kg=DEFAULT_FUEL_EFFECT_S_PER_KG,
        estimated=False,
        r_squared=0.0,
        n_laps=0,
        n_compounds=0,
        note=note,
    )


def estimate_fuel_effect(
    raw_times_s: np.ndarray,
    tyre_ages: np.ndarray,
    fuel_remaining_kg: np.ndarray,
    compounds: list[str],
) -> FuelEstimate:
    """Jointly fit compound pace, degradation and a shared fuel coefficient.

    Falls back to the global default whenever the data cannot support an estimate —
    too few laps, a single stint, a rank-deficient design, or a physically implausible
    result. Silently returning a bad number would be worse than admitting the default.
    """
    times = np.asarray(raw_times_s, dtype=float)
    ages = np.asarray(tyre_ages, dtype=float)
    fuel = np.asarray(fuel_remaining_kg, dtype=float)

    if len(times) < MIN_LAPS_FOR_ESTIMATE:
        return _fallback(f"only {len(times)} clean laps")

    unique = sorted(set(compounds))
    if len(unique) < MIN_STINTS_FOR_ESTIMATE:
        return _fallback(f"only {len(unique)} compound(s) — fuel is not separable")

    # Design: [intercept per compound | age slope per compound | fuel]
    n = len(times)
    columns = []
    for compound in unique:
        indicator = np.array([1.0 if c == compound else 0.0 for c in compounds])
        columns.append(indicator)
        columns.append(indicator * ages)
    columns.append(fuel)
    design = np.column_stack(columns)

    # A rank-deficient design means the resets do not actually separate the effects.
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return _fallback("design is rank-deficient — stints do not separate fuel from wear")

    coeffs, *_ = np.linalg.lstsq(design, times, rcond=None)
    k = float(coeffs[-1])

    residuals = times - design @ coeffs
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((times - times.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    if not (MIN_PLAUSIBLE_S_PER_KG <= k <= MAX_PLAUSIBLE_S_PER_KG):
        return _fallback(f"fitted {k:+.3f} s/kg is outside the plausible range")

    return FuelEstimate(
        s_per_kg=k,
        estimated=True,
        r_squared=r_squared,
        n_laps=n,
        n_compounds=len(unique),
        note="fitted from stint resets",
    )
