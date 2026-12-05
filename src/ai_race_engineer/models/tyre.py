"""Tyre degradation.

A stint's fuel-corrected lap times, fitted against tyre age. Linear is the honest
default: with ~15-30 clean laps per stint, a quadratic mostly fits noise. Quadratic is
available for stints long enough to show a genuine cliff.

This is a least-squares curve fit — milliseconds on CPU. No training, no GPU.

Every fit carries a 95% confidence interval on the degradation rate. That interval, not
R², is what says whether a fit can be trusted. R² measures how much of the lap-time
variation the slope explains — so on a genuinely flat stint (Monza) it is low even when
the slope is pinned down precisely, and a perfectly good "this stint barely degraded"
result gets thrown away. The interval answers the question that actually matters: how
sure are we about the degradation rate?
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

MIN_LAPS_FOR_FIT = 5


@dataclass(frozen=True)
class DegradationFit:
    """Result of fitting lap time against tyre age."""

    base_pace_s: float  # modelled lap time at zero tyre age
    deg_rate_s_per_lap: float  # linear degradation
    curvature_s_per_lap2: float  # 0.0 for a linear fit
    r_squared: float
    n_laps: int
    deg_std_err_s_per_lap: float = 0.0  # standard error of the degradation rate
    deg_ci95_s_per_lap: float = 0.0  # half-width of its 95% confidence interval

    @property
    def deg_ci95_range(self) -> tuple[float, float]:
        """(low, high) 95% interval on the degradation rate."""
        return (
            self.deg_rate_s_per_lap - self.deg_ci95_s_per_lap,
            self.deg_rate_s_per_lap + self.deg_ci95_s_per_lap,
        )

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
    # Columns [1, age] or [1, age, age²], so the coefficient covariance comes out directly.
    design = np.vander(ages, degree + 1, increasing=True)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("tyre ages do not vary enough to fit a degradation rate")
    coeffs, *_ = np.linalg.lstsq(design, times, rcond=None)

    residuals = times - design @ coeffs
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((times - times.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Standard error of the slope: residual variance scaled by how spread out the ages
    # are. Few laps or noisy laps -> wide interval. Student's t, not 1.96: with 5-15 laps
    # the normal approximation is noticeably too confident.
    dof = len(ages) - design.shape[1]
    residual_variance = ss_res / dof
    covariance = residual_variance * np.linalg.inv(design.T @ design)
    slope_se = float(np.sqrt(max(covariance[1, 1], 0.0)))
    ci95 = float(stats.t.ppf(0.975, dof)) * slope_se

    intercept, slope = float(coeffs[0]), float(coeffs[1])
    curvature = float(coeffs[2]) if quadratic else 0.0

    return DegradationFit(
        base_pace_s=float(intercept),
        deg_rate_s_per_lap=float(slope),
        curvature_s_per_lap2=float(curvature),
        r_squared=float(r_squared),
        n_laps=len(ages),
        deg_std_err_s_per_lap=slope_se,
        deg_ci95_s_per_lap=ci95,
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
