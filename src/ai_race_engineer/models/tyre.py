"""Tyre degradation.

A stint's fuel-corrected lap times, fitted against tyre age. Linear is the honest
default: with ~15-30 clean laps per stint, a quadratic mostly fits noise. Quadratic is
available for stints long enough to show a genuine cliff.

This is a least-squares curve fit — milliseconds on CPU. No training, no GPU.
"""

from dataclasses import dataclass

import numpy as np

MIN_LAPS_FOR_FIT = 5


@dataclass(frozen=True)
class DegradationFit:
    """Result of fitting lap time against tyre age."""

    base_pace_s: float  # modelled lap time at zero tyre age
    deg_rate_s_per_lap: float  # linear degradation
    curvature_s_per_lap2: float  # 0.0 for a linear fit
    r_squared: float
    n_laps: int

    def predicted_lap_time(self, tyre_age_laps: float) -> float:
        """Modelled lap time at a given tyre age."""
        return (
            self.base_pace_s
            + self.deg_rate_s_per_lap * tyre_age_laps
            + self.curvature_s_per_lap2 * tyre_age_laps**2
        )

    def cumulative_time(self, n_laps: int, start_age: int = 0) -> float:
        """Total time to run ``n_laps`` starting from ``start_age`` tyre age."""
        return sum(self.predicted_lap_time(start_age + i) for i in range(n_laps))


def fit_degradation(
    tyre_ages: list[float] | np.ndarray,
    fuel_corrected_times: list[float] | np.ndarray,
    quadratic: bool = False,
) -> DegradationFit:
    """Fit degradation over one stint.

    Args:
        tyre_ages: Tyre age in laps for each sample.
        fuel_corrected_times: Lap times, already fuel-corrected and cleaned of
            SC/VSC/in/out/traffic laps. Passing raw lap times here will produce a
            confident, wrong answer.
        quadratic: Fit a curvature term. Only worth it on long stints.

    Raises:
        ValueError: If given fewer than ``MIN_LAPS_FOR_FIT`` samples.
    """
    ages = np.asarray(tyre_ages, dtype=float)
    times = np.asarray(fuel_corrected_times, dtype=float)

    if ages.shape != times.shape:
        raise ValueError("tyre_ages and fuel_corrected_times must be the same length")
    if len(ages) < MIN_LAPS_FOR_FIT:
        raise ValueError(
            f"need at least {MIN_LAPS_FOR_FIT} clean laps to fit degradation, got {len(ages)}"
        )

    degree = 2 if quadratic else 1
    coeffs = np.polyfit(ages, times, degree)

    residuals = times - np.polyval(coeffs, ages)
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((times - times.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    if quadratic:
        curvature, slope, intercept = coeffs
    else:
        curvature = 0.0
        slope, intercept = coeffs

    return DegradationFit(
        base_pace_s=float(intercept),
        deg_rate_s_per_lap=float(slope),
        curvature_s_per_lap2=float(curvature),
        r_squared=float(r_squared),
        n_laps=len(ages),
    )


def compound_crossover_lap(
    faster_start: DegradationFit,
    slower_start: DegradationFit,
    max_laps: int = 60,
) -> int | None:
    """Lap at which the initially-slower compound becomes cumulatively quicker.

    The classic soft-vs-hard question: the soft is quicker now, but degrades faster.
    Returns the stint length at which total elapsed time favours ``slower_start``, or
    ``None`` if it never does within ``max_laps``.
    """
    for n in range(1, max_laps + 1):
        if slower_start.cumulative_time(n) < faster_start.cumulative_time(n):
            return n
    return None
