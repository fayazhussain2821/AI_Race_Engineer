"""Turn a race session into agent-ready facts.

The agent never sees raw DataFrames. It sees this: a compact, typed summary with
confidence attached to every fitted number, so it can reason about *how much to trust*
each figure rather than treating a 5-lap noise fit as gospel.
"""

from dataclasses import asdict, dataclass, field

from ai_race_engineer.data.session import (
    CleanLaps,
    Stint,
    clean_laps_for_driver,
    get_stints,
    session_summary,
)
from ai_race_engineer.models.tyre import MIN_LAPS_FOR_FIT, DegradationFit, fit_degradation

# A stint is trusted when its degradation rate is pinned down to within this many seconds
# per lap (half-width of the 95% interval). Typical degradation runs ~0.05-0.20 s/lap, so
# an uncertainty of ±0.05 is the point past which the number stops being useful for a call.
#
# This replaced an R² threshold (0.5). R² rejects genuinely flat stints — little variation
# to explain means a low R² however precise the slope — which is why every Monza stint was
# flagged weak. The interval keeps those and still rejects short, noisy ones.
MAX_TRUSTED_DEG_CI95_S_PER_LAP = 0.05


@dataclass
class StintAnalysis:
    """One stint, fitted."""

    stint_number: int
    compound: str
    start_lap: int
    end_lap: int
    n_laps: int
    n_clean_laps: int
    base_pace_s: float | None = None
    deg_rate_s_per_lap: float | None = None
    r_squared: float | None = None
    deg_ci95_s_per_lap: float | None = None  # ± half-width of the 95% interval
    trusted: bool = False
    note: str = ""

    @property
    def fit(self) -> DegradationFit | None:
        if self.base_pace_s is None or self.deg_rate_s_per_lap is None:
            return None
        return DegradationFit(
            base_pace_s=self.base_pace_s,
            deg_rate_s_per_lap=self.deg_rate_s_per_lap,
            curvature_s_per_lap2=0.0,
            r_squared=self.r_squared or 0.0,
            n_laps=self.n_clean_laps,
            deg_ci95_s_per_lap=self.deg_ci95_s_per_lap or 0.0,
        )


@dataclass
class DriverAnalysis:
    """A driver's whole race, stint by stint."""

    driver: str
    total_clean_laps: int
    laps_dropped: int
    stints: list[StintAnalysis] = field(default_factory=list)

    @property
    def trusted_stints(self) -> list[StintAnalysis]:
        return [s for s in self.stints if s.trusted]

    def to_dict(self) -> dict:
        return {
            "driver": self.driver,
            "total_clean_laps": self.total_clean_laps,
            "laps_dropped": self.laps_dropped,
            "stints": [asdict(s) for s in self.stints],
        }


def analyse_stint(stint: Stint, clean: CleanLaps) -> StintAnalysis:
    """Fit one stint, honestly reporting when there isn't enough signal."""
    subset = clean.for_stint(stint)
    analysis = StintAnalysis(
        stint_number=stint.stint_number,
        compound=stint.compound,
        start_lap=stint.start_lap,
        end_lap=stint.end_lap,
        n_laps=stint.n_laps,
        n_clean_laps=len(subset),
    )

    if len(subset) < MIN_LAPS_FOR_FIT:
        analysis.note = f"only {len(subset)} clean laps — too few to fit"
        return analysis

    fit = fit_degradation(subset.tyre_ages, subset.corrected_times_s)
    analysis.base_pace_s = round(fit.base_pace_s, 3)
    analysis.deg_rate_s_per_lap = round(fit.deg_rate_s_per_lap, 4)
    analysis.r_squared = round(fit.r_squared, 3)
    analysis.deg_ci95_s_per_lap = round(fit.deg_ci95_s_per_lap, 4)

    _, high = fit.deg_ci95_range
    if fit.deg_ci95_s_per_lap > MAX_TRUSTED_DEG_CI95_S_PER_LAP:
        analysis.note = (
            f"weak fit (±{fit.deg_ci95_s_per_lap:.3f} s/lap at 95%) — treat as indicative only"
        )
    elif high < 0:
        # Confidently negative: tyres don't get faster with age, so something else is
        # moving lap times (track evolution, a fuel-correction error).
        analysis.note = "negative degradation — likely track evolution or a short stint"
    else:
        # Includes a precise slope near zero: "this stint barely degraded" is a finding.
        analysis.trusted = True

    return analysis


def analyse_driver(session, driver: str, clean: CleanLaps | None = None) -> DriverAnalysis:
    """Fit every stint for one driver.

    Args:
        clean: Pre-cleaned laps. Pass these in when the caller needs non-default
            cleaning (e.g. a fitted fuel effect); otherwise they are built here.
    """
    if clean is None:
        clean = clean_laps_for_driver(session, driver)
    stints = get_stints(session, driver)

    return DriverAnalysis(
        driver=driver,
        total_clean_laps=len(clean),
        laps_dropped=clean.n_dropped,
        stints=[analyse_stint(s, clean) for s in stints],
    )


def race_report(session, drivers: list[str]) -> dict:
    """Full analysis for a set of drivers, ready to hand to the agent."""
    return {
        "session": session_summary(session),
        "drivers": {d: analyse_driver(session, d).to_dict() for d in drivers},
    }


def _ci(stint: dict) -> str:
    """'±0.012 ' when an interval is known; empty for reports saved before it existed."""
    ci = stint.get("deg_ci95_s_per_lap")
    return f"±{ci:.3f} " if ci is not None else ""


def format_report(report: dict) -> str:
    """Human-readable rendering. Also what gets put in the agent's context."""
    s = report["session"]
    lines = [
        f"{s['year']} {s['event_name']} — {s['session_type']}, {s['total_laps']} laps",
        "",
    ]

    for driver, data in report["drivers"].items():
        lines.append(
            f"{driver}: {data['total_clean_laps']} clean laps "
            f"({data['laps_dropped']} dropped as unrepresentative)"
        )
        for st in data["stints"]:
            if st["deg_rate_s_per_lap"] is None:
                lines.append(
                    f"  Stint {st['stint_number']} {st['compound']:<9} "
                    f"laps {st['start_lap']:>2}-{st['end_lap']:<2}  {st['note']}"
                )
                continue
            flag = "" if st["trusted"] else "  ⚠ " + st["note"]
            lines.append(
                f"  Stint {st['stint_number']} {st['compound']:<9} "
                f"laps {st['start_lap']:>2}-{st['end_lap']:<2}  "
                f"deg {st['deg_rate_s_per_lap']:+.3f} {_ci(st)}s/lap  "
                f"base {st['base_pace_s']:.2f}s  "
                f"R²={st['r_squared']:.2f}{flag}"
            )
        lines.append("")

    return "\n".join(lines)
