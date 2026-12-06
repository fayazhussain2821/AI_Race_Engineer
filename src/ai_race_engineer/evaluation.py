"""Replay real races and score the engine's stop-lap calls against what the teams did.

The ROADMAP's bar for Phase 4: replaying a known race, recommended stop laps should land
within ±2 laps of the team's actual stop on at least 70% of stints.

No hindsight on the current tyres
---------------------------------
For each stop a driver made, the engine is asked once, at a **decision lap**: a fixed number
of laps into the stint (10 by default). It fits the current stint using **only laps up to
that point**. Asking a few laps before the real stop instead would leak the answer, because
when to ask would then depend on when they actually stopped.

What the engine still knows that it shouldn't
---------------------------------------------
The fresh-tyre model comes from the driver's **actual next stint**: which compound they
switched to and how it degraded. That is future information. This version is therefore an
**upper bound** on the engine's real-time accuracy, labelled as such in every report. Replacing
it with a model built only from laps the field has already run is the next step.

Two more limits are stated rather than hidden:

* The optimiser assumes one more stop and then the flag. That is exactly the question at a
  driver's **final** stop, and the wrong question at any earlier one (a two-stopper's first
  stop is not "one stop to the flag"). Results are split that way. Knowing which stop was the
  last uses hindsight, but only to group the report; the engine never sees it.
* It knows nothing of rivals, safety cars or track position — the things teams pit for.

A naive baseline (stop halfway through the remaining race) is scored on the same stops, so
the engine has something to beat.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from ai_race_engineer.analysis import MAX_TRUSTED_DEG_CI95_S_PER_LAP, DriverAnalysis
from ai_race_engineer.data.session import CleanLaps, Stint
from ai_race_engineer.models.pitstop import optimal_stop_lap
from ai_race_engineer.models.tyre import MIN_LAPS_FOR_FIT, DegradationFit, fit_degradation

DEFAULT_DECISION_AFTER_LAPS = 10
DEFAULT_TOLERANCE_LAPS = 2
BOOTSTRAP_RESAMPLES = 10_000


@dataclass
class StopEval:
    """One real stop, and what the engine and the baseline would have called."""

    race: str
    driver: str
    stint_number: int
    compound: str
    next_compound: str
    driver_stints: int
    actual_stop_lap: int
    is_final_stop: bool = False
    decision_lap: int | None = None
    predicted_stop_lap: int | None = None
    predicted_range: tuple[int, int] | None = None
    baseline_stop_lap: int | None = None
    skipped: str | None = None

    @property
    def evaluated(self) -> bool:
        return self.skipped is None

    @property
    def error_laps(self) -> int | None:
        if self.predicted_stop_lap is None:
            return None
        return self.predicted_stop_lap - self.actual_stop_lap

    @property
    def baseline_error_laps(self) -> int | None:
        if self.baseline_stop_lap is None:
            return None
        return self.baseline_stop_lap - self.actual_stop_lap

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "error_laps": self.error_laps,
            "baseline_error_laps": self.baseline_error_laps,
        }


def _with_deg(fit: DegradationFit, deg: float) -> DegradationFit:
    return DegradationFit(fit.base_pace_s, deg, fit.curvature_s_per_lap2, fit.r_squared, fit.n_laps)


def _ends(fit: DegradationFit) -> tuple[DegradationFit, DegradationFit]:
    low, high = fit.deg_ci95_range
    return _with_deg(fit, low), _with_deg(fit, high)


def replay_stop(
    race: str,
    clean: CleanLaps,
    stints: list[Stint],
    stint_index: int,
    next_fit: DegradationFit | None,
    total_laps: int,
    pit_loss_s: float,
    decision_after: int = DEFAULT_DECISION_AFTER_LAPS,
) -> StopEval:
    """Ask the engine about one stop, seeing only the current stint's laps so far."""
    current, following = stints[stint_index], stints[stint_index + 1]
    result = StopEval(
        race=race,
        driver=clean.driver,
        stint_number=current.stint_number,
        compound=current.compound,
        next_compound=following.compound,
        driver_stints=len(stints),
        actual_stop_lap=current.end_lap,
        is_final_stop=stint_index == len(stints) - 2,
    )

    decision_lap = current.start_lap + decision_after
    if current.end_lap <= decision_lap:
        result.skipped = "stopped before the decision lap"
        return result
    result.decision_lap = decision_lap

    stint_laps = clean.for_stint(current)
    known = stint_laps.lap_numbers <= decision_lap  # the cutoff: no laps from the future
    if known.sum() < MIN_LAPS_FOR_FIT:
        result.skipped = "too few clean laps before the decision lap"
        return result

    fit = fit_degradation(stint_laps.tyre_ages[known], stint_laps.corrected_times_s[known])
    if fit.deg_ci95_s_per_lap > MAX_TRUSTED_DEG_CI95_S_PER_LAP:
        result.skipped = "current-stint fit not trusted at the decision lap"
        return result
    if next_fit is None:
        result.skipped = "no trusted fit for the next compound"
        return result

    last_known_lap = stint_laps.lap_numbers[known].max()
    tyre_age = int(stint_laps.tyre_ages[known].max() + (decision_lap - last_known_lap))

    def best(cur: DegradationFit, new: DegradationFit) -> int:
        lap, _ = optimal_stop_lap(cur, new, decision_lap, total_laps, tyre_age, pit_loss_s)
        return lap

    result.predicted_stop_lap = best(fit, next_fit)
    laps = [best(c, n) for c, n in product(_ends(fit), _ends(next_fit))]
    result.predicted_range = (min(laps), max(laps))
    result.baseline_stop_lap = decision_lap + (total_laps - decision_lap) // 2
    return result


def replay_driver(
    race: str,
    clean: CleanLaps,
    stints: list[Stint],
    analysis: DriverAnalysis,
    total_laps: int,
    pit_loss_s: float,
    decision_after: int = DEFAULT_DECISION_AFTER_LAPS,
) -> list[StopEval]:
    """Every stop one driver made in one race."""
    fits = {s.stint_number: s for s in analysis.stints}
    results = []
    for index in range(len(stints) - 1):
        following = fits.get(stints[index + 1].stint_number)
        next_fit = following.fit if following is not None and following.trusted else None
        results.append(
            replay_stop(
                race, clean, stints, index, next_fit, total_laps, pit_loss_s, decision_after
            )
        )
    return results


def _bootstrap_rate(hits: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(hits, size=(BOOTSTRAP_RESAMPLES, len(hits)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarise(
    results: list[StopEval], tolerance: int = DEFAULT_TOLERANCE_LAPS, label: str = "all"
) -> dict:
    """Hit rate within ±tolerance laps, with a bootstrap interval, for engine and baseline."""
    done = [r for r in results if r.evaluated]
    summary: dict = {
        "group": label,
        "stops": len(results),
        "evaluated": len(done),
        "skipped": dict(Counter(r.skipped for r in results if not r.evaluated)),
    }
    if not done:
        return summary
    for name, errors in (
        ("engine", np.array([r.error_laps for r in done], dtype=float)),
        ("baseline", np.array([r.baseline_error_laps for r in done], dtype=float)),
    ):
        hits = (np.abs(errors) <= tolerance).astype(float)
        low, high = _bootstrap_rate(hits)
        summary[name] = {
            "hit_rate": round(float(hits.mean()), 3),
            "hit_rate_ci95": [round(low, 3), round(high, 3)],
            "mean_abs_error_laps": round(float(np.abs(errors).mean()), 1),
            # positive = calls the stop later than the team did
            "mean_signed_error_laps": round(float(errors.mean()), 1),
        }
    return summary


def markdown(summaries: list[dict], tolerance: int) -> str:
    lines = [
        f"| group | evaluated / stops | engine within ±{tolerance} laps [95% CI] "
        f"| engine bias | baseline within ±{tolerance} [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for s in summaries:
        if "engine" not in s:
            lines.append(f"| {s['group']} | 0 / {s['stops']} | – | – | – |")
            continue
        e, b = s["engine"], s["baseline"]
        lines.append(
            f"| {s['group']} | {s['evaluated']} / {s['stops']} "
            f"| {e['hit_rate']:.0%} [{e['hit_rate_ci95'][0]:.0%}, {e['hit_rate_ci95'][1]:.0%}] "
            f"| {e['mean_signed_error_laps']:+.1f} laps "
            f"| {b['hit_rate']:.0%} [{b['hit_rate_ci95'][0]:.0%}, {b['hit_rate_ci95'][1]:.0%}] |"
        )
    return "\n".join(lines)
