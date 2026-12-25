"""Strategy maths on fits looked up by driver and stint, never on numbers the LLM typed.

The strategy tools used to take ``base_pace_s`` and ``deg_rate_s_per_lap`` as arguments. The
LLM had to read those off an earlier tool result and type them back in, which invited
transcription errors, and the tools rebuilt each fit with ``r_squared=1.0`` — so a weak fit
went into the undercut maths looking perfect.

Here the caller names a stint ("VER, stint 2") and the fit is fetched from the analysis.
Two things follow:

* **Untrusted fits are refused by default.** A strategy call built on a degradation rate
  known only to ±0.10 s/lap is not a call. The refusal says why, so the agent can say so.
* **Uncertainty is carried through.** Every fit has a 95% interval on its degradation rate,
  so each answer is also computed at both ends of those intervals and reported as a range.
  "Undercut gains +5.2 s (+4.1 to +6.3)" is a different call from "+0.4 s (-1.8 to +2.6)".

Only the degradation rate's uncertainty is propagated; base pace is taken as fitted.
"""

from dataclasses import dataclass
from itertools import product

from ai_race_engineer.analysis import DriverAnalysis, StintAnalysis
from ai_race_engineer.models.pitstop import optimal_stop_lap, undercut_delta
from ai_race_engineer.models.tyre import DegradationFit, compound_crossover_lap


class FitUnavailable(LookupError):
    """The requested stint has no fit good enough to compute with. The message says why."""


@dataclass(frozen=True)
class StintRef:
    """Which fit was used, reported back so every number can be traced to its source."""

    driver: str
    stint_number: int
    compound: str
    laps: str
    base_pace_s: float
    deg_rate_s_per_lap: float
    deg_ci95_s_per_lap: float
    trusted: bool

    def as_dict(self) -> dict:
        return {
            "driver": self.driver,
            "stint": self.stint_number,
            "compound": self.compound,
            "laps": self.laps,
            "base_pace_s": self.base_pace_s,
            "deg_s_per_lap": f"{self.deg_rate_s_per_lap:+.3f} ±{self.deg_ci95_s_per_lap:.3f}",
            "trusted": self.trusted,
        }


def stint_fit(
    analysis: DriverAnalysis, stint_number: int, allow_untrusted: bool = False
) -> tuple[DegradationFit, StintRef]:
    """The fitted degradation for one stint, or ``FitUnavailable`` saying why not."""
    stint: StintAnalysis | None = next(
        (s for s in analysis.stints if s.stint_number == stint_number), None
    )
    if stint is None:
        available = ", ".join(f"{s.stint_number} ({s.compound})" for s in analysis.stints)
        raise FitUnavailable(
            f"{analysis.driver} has no stint {stint_number}; stints are: {available}"
        )
    fit = stint.fit
    if fit is None:
        raise FitUnavailable(f"{analysis.driver} stint {stint_number}: {stint.note}")
    if not stint.trusted and not allow_untrusted:
        raise FitUnavailable(
            f"{analysis.driver} stint {stint_number} ({stint.compound}) is not trusted: "
            f"{stint.note}. No strategy call can be based on it."
        )
    ref = StintRef(
        driver=analysis.driver,
        stint_number=stint.stint_number,
        compound=stint.compound,
        laps=f"{stint.start_lap}-{stint.end_lap}",
        base_pace_s=fit.base_pace_s,
        deg_rate_s_per_lap=fit.deg_rate_s_per_lap,
        deg_ci95_s_per_lap=fit.deg_ci95_s_per_lap,
        trusted=stint.trusted,
    )
    return fit, ref


def _with_deg(fit: DegradationFit, deg: float) -> DegradationFit:
    return DegradationFit(
        base_pace_s=fit.base_pace_s,
        deg_rate_s_per_lap=deg,
        curvature_s_per_lap2=fit.curvature_s_per_lap2,
        r_squared=fit.r_squared,
        n_laps=fit.n_laps,
        deg_std_err_s_per_lap=fit.deg_std_err_s_per_lap,
        deg_ci95_s_per_lap=fit.deg_ci95_s_per_lap,
    )


def _ends(fit: DegradationFit) -> tuple[DegradationFit, DegradationFit]:
    """The fit at the low and the high end of its degradation interval."""
    low, high = fit.deg_ci95_range
    return _with_deg(fit, low), _with_deg(fit, high)


def undercut(
    attacker: DriverAnalysis,
    fresh_stint: int,
    defender: DriverAnalysis,
    rival_stint: int,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    pit_loss_s: float,
    laps_before_rival_stops: int = 2,
    allow_untrusted: bool = False,
) -> dict:
    """Undercut on ``defender``, with our fresh tyres modelled by ``attacker``'s ``fresh_stint``."""
    ours, our_ref = stint_fit(attacker, fresh_stint, allow_untrusted)
    theirs, their_ref = stint_fit(defender, rival_stint, allow_untrusted)

    def run(our_fit: DegradationFit, their_fit: DegradationFit):
        return undercut_delta(
            our_fresh=our_fit,
            rival_current=their_fit,
            rival_tyre_age=rival_tyre_age,
            gap_to_rival_s=gap_to_rival_s,
            pit_loss_s=pit_loss_s,
            laps_before_rival_stops=laps_before_rival_stops,
        )

    result = run(ours, theirs)
    gains = [run(o, t).net_gain_s for o, t in product(_ends(ours), _ends(theirs))]
    low, high = min(gains), max(gains)
    return {
        "net_gain_s": round(result.net_gain_s, 2),
        "net_gain_range_s": [round(low, 2), round(high, 2)],
        "works": result.works,
        # A call only stands if it holds across the whole interval.
        "verdict": "works" if low > 0 else "fails" if high < 0 else "too close to call",
        "rival_must_stay_out_laps": result.rival_must_stay_out_laps,
        "assumptions": {
            "pit_loss_s": pit_loss_s,
            "laps_before_rival_stops": laps_before_rival_stops,
            "gap_to_rival_s": gap_to_rival_s,
            "rival_tyre_age": rival_tyre_age,
        },
        "fits_used": {"our_fresh": our_ref.as_dict(), "rival_current": their_ref.as_dict()},
    }


def pit_window(
    analysis: DriverAnalysis,
    current_stint: int,
    fresh_stint: int,
    current_lap: int,
    current_tyre_age: int,
    total_laps: int,
    pit_loss_s: float,
    allow_untrusted: bool = False,
) -> dict:
    """Best stop lap from ``current_lap``, plus how far it moves across the intervals."""
    current, current_ref = stint_fit(analysis, current_stint, allow_untrusted)
    fresh, fresh_ref = stint_fit(analysis, fresh_stint, allow_untrusted)

    def best(cur: DegradationFit, new: DegradationFit) -> int:
        lap, _ = optimal_stop_lap(cur, new, current_lap, total_laps, current_tyre_age, pit_loss_s)
        return lap

    lap, total = optimal_stop_lap(
        current, fresh, current_lap, total_laps, current_tyre_age, pit_loss_s
    )
    laps = [best(c, n) for c, n in product(_ends(current), _ends(fresh))]
    return {
        "optimal_stop_lap": lap,
        "stop_lap_range": [min(laps), max(laps)],
        "laps_from_now": lap - current_lap,
        "total_remaining_time_s": round(total, 2),
        "assumptions": {
            "pit_loss_s": pit_loss_s,
            "total_laps": total_laps,
            "current_lap": current_lap,
            "current_tyre_age": current_tyre_age,
        },
        "fits_used": {"current": current_ref.as_dict(), "fresh": fresh_ref.as_dict()},
    }


def crossover(
    analysis_a: DriverAnalysis,
    stint_a: int,
    analysis_b: DriverAnalysis,
    stint_b: int,
    max_laps: int = 60,
    allow_untrusted: bool = False,
) -> dict:
    """Stint length past which the compound that starts slower becomes cumulatively quicker."""
    fit_a, ref_a = stint_fit(analysis_a, stint_a, allow_untrusted)
    fit_b, ref_b = stint_fit(analysis_b, stint_b, allow_untrusted)
    (faster, fast_ref), (slower, slow_ref) = sorted(
        [(fit_a, ref_a), (fit_b, ref_b)], key=lambda pair: pair[0].base_pace_s
    )
    lap = compound_crossover_lap(faster, slower, max_laps=max_laps)
    ends = [
        compound_crossover_lap(f, s, max_laps=max_laps)
        for f, s in product(_ends(faster), _ends(slower))
    ]
    found = [e for e in [lap, *ends] if e is not None]
    never = None in ends
    if lap is None:
        summary = (
            f"On the best estimate the {slow_ref.compound} never becomes quicker overall "
            f"within {max_laps} laps."
        )
    else:
        slower = slow_ref.compound
        summary = f"On the best estimate the {slower} becomes quicker overall after {lap} laps."
    return {
        "summary": summary,
        "crossover_lap": lap,
        # An open upper end (None) means some cases do not cross within max_laps.
        "crossover_range": [min(found), None if never else max(found)] if found else None,
        "never_crosses_in_some_cases": never,
        "quicker_when_new": fast_ref.compound,
        "lasts_longer": slow_ref.compound,
        "max_laps": max_laps,
        "fits_used": {
            "quicker_when_new": fast_ref.as_dict(),
            "slower_when_new": slow_ref.as_dict(),
        },
    }
