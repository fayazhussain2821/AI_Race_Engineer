"""A fresh-tyre model built only from laps the field has already run.

At lap L, a pit wall deciding whether to switch to compound C has not seen its own driver on
fresh C tyres. What it has seen is everyone else: drivers who started on C, or have already
switched to it. This module turns those laps into a degradation fit for *our* car on C.

Two pieces:

1. **Degradation rate on C**, from every driver's C laps up to L. Each driver gets their own
   intercept (cars differ by seconds a lap) and they share one slope. The slope is estimated
   within each driver's laps — how their lap time changed as their tyres aged — so car pace
   never leaks into it.

2. **Our base pace on C.** We have not run it, so carry our car's offset across: how much
   quicker or slower than the field we are on our current compound, applied to the field's
   base pace on C. "Two tenths faster than average on mediums" becomes "two tenths faster than
   average on hards".

Stated limits: the offset assumes cars rank the same on every compound; the field average on
each compound comes from whichever cars happen to be on it, which may not be a fair sample;
and track evolution between their laps and ours is ignored.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ai_race_engineer.models.tyre import MIN_LAPS_FOR_FIT, DegradationFit


@dataclass(frozen=True)
class FieldCompound:
    """What the field has shown on one compound so far."""

    compound: str
    deg_rate_s_per_lap: float
    deg_ci95_s_per_lap: float
    driver_bases: dict[str, float]  # each driver's fitted lap time at tyre age 0
    n_laps: int

    @property
    def mean_base_s(self) -> float:
        return float(np.mean(list(self.driver_bases.values())))


def pooled_compound_fit(
    drivers: list[str],
    ages: np.ndarray,
    times: np.ndarray,
    compound: str,
) -> FieldCompound | None:
    """Shared degradation slope with one intercept per driver (a fixed-effects fit).

    Returns None when the data cannot support a slope: too few laps, or no driver whose tyre
    age varied.
    """
    ages = np.asarray(ages, dtype=float)
    times = np.asarray(times, dtype=float)
    names = np.asarray(drivers)
    if len(ages) < MIN_LAPS_FOR_FIT:
        return None

    # Demean within each driver: what is left is how lap time moved with tyre age.
    age_dev = np.empty_like(ages)
    time_dev = np.empty_like(times)
    for name in np.unique(names):
        mask = names == name
        age_dev[mask] = ages[mask] - ages[mask].mean()
        time_dev[mask] = times[mask] - times[mask].mean()

    sxx = float(np.sum(age_dev**2))
    if sxx == 0:
        return None
    slope = float(np.sum(age_dev * time_dev) / sxx)

    n_drivers = len(np.unique(names))
    dof = len(ages) - n_drivers - 1
    if dof < 1:
        return None
    residuals = time_dev - slope * age_dev
    slope_se = float(np.sqrt(np.sum(residuals**2) / dof / sxx))
    ci95 = float(stats.t.ppf(0.975, dof)) * slope_se

    bases = {
        str(name): float(times[names == name].mean() - slope * ages[names == name].mean())
        for name in np.unique(names)
    }
    return FieldCompound(compound, slope, ci95, bases, len(ages))


def fresh_fit_for(
    driver: str,
    current_base_s: float,
    current: FieldCompound,
    target: FieldCompound,
) -> DegradationFit:
    """Our car on the target compound: the field's slope, and our offset carried across."""
    # Use the field average on our current compound *without* us, so our own pace does not
    # pull the reference toward us and shrink our offset.
    others = [b for name, b in current.driver_bases.items() if name != driver]
    reference = float(np.mean(others)) if others else current.mean_base_s
    offset = current_base_s - reference
    return DegradationFit(
        base_pace_s=target.mean_base_s + offset,
        deg_rate_s_per_lap=target.deg_rate_s_per_lap,
        curvature_s_per_lap2=0.0,
        r_squared=0.0,
        n_laps=target.n_laps,
        deg_ci95_s_per_lap=target.deg_ci95_s_per_lap,
    )
