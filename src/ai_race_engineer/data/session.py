"""FastF1 session loading and lap cleaning.

This module is where accuracy is won or lost. A degradation fit over *raw* lap times is
worse than useless — it will confidently report that tyres get faster, because fuel burn
outruns tyre wear. Three things have to happen first:

1. Drop laps that aren't representative (safety car, VSC, yellows, in/out laps, errors).
2. Correct for fuel burn (~0.03 s/lap/kg).
3. Track tyre age within each stint.

Everything downstream assumes this module did its job.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ai_race_engineer.config import settings
from ai_race_engineer.models.fuel import DEFAULT_FUEL_EFFECT_S_PER_KG, fuel_corrected_lap_time
from ai_race_engineer.models.fuel_effect import FuelEstimate, estimate_fuel_effect

# F1 cars start a race with up to 110 kg of fuel.
RACE_START_FUEL_KG = 110.0

# FastF1 track status codes. "1" is the only one that means racing normally.
TRACK_STATUS_CLEAR = "1"


@dataclass(frozen=True)
class Stint:
    """One stint on one set of tyres."""

    driver: str
    stint_number: int
    compound: str
    start_lap: int
    end_lap: int
    n_laps: int

    @property
    def label(self) -> str:
        return f"Stint {self.stint_number} ({self.compound}, laps {self.start_lap}-{self.end_lap})"


@dataclass(frozen=True)
class CleanLaps:
    """Cleaned, fuel-corrected laps for one driver, ready to fit."""

    driver: str
    lap_numbers: np.ndarray
    tyre_ages: np.ndarray
    raw_times_s: np.ndarray
    corrected_times_s: np.ndarray
    compounds: list[str]
    n_dropped: int
    fuel_remaining_kg: np.ndarray | None = None
    fuel_estimate: "FuelEstimate | None" = None

    def __len__(self) -> int:
        return len(self.lap_numbers)

    def for_stint(self, stint: Stint) -> "CleanLaps":
        """Subset to a single stint."""
        mask = (self.lap_numbers >= stint.start_lap) & (self.lap_numbers <= stint.end_lap)
        return CleanLaps(
            driver=self.driver,
            lap_numbers=self.lap_numbers[mask],
            tyre_ages=self.tyre_ages[mask],
            raw_times_s=self.raw_times_s[mask],
            corrected_times_s=self.corrected_times_s[mask],
            fuel_remaining_kg=(
                self.fuel_remaining_kg[mask] if self.fuel_remaining_kg is not None else None
            ),
            fuel_estimate=self.fuel_estimate,
            compounds=[c for c, m in zip(self.compounds, mask, strict=True) if m],
            n_dropped=0,
        )


def _enable_cache(cache_dir: Path | None = None) -> None:
    """Point FastF1 at an on-disk cache.

    Without this every run re-downloads the session, which is slow and will get you
    rate-limited by the timing service.
    """
    import fastf1

    path = cache_dir or settings.fastf1_cache_dir
    path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(path))


DATA_SOURCES = ("fastf1", "openf1")


def load_session(
    year: int,
    circuit: str,
    session_type: str = "R",
    with_telemetry: bool = False,
    cache_dir: Path | None = None,
    source: str | None = None,
):
    """Load an F1 session.

    Args:
        year: Season. FastF1 telemetry coverage begins in 2018.
        circuit: Event name, e.g. "Austria", "Monza", or a round number.
        session_type: "R", "Q", "S", "FP1", "FP2", "FP3".
        with_telemetry: Load full car telemetry. Much slower and not needed for
            strategy work — laps and stints are enough.
        cache_dir: Override the cache location.
        source: "fastf1" or "openf1". Defaults to the ``RACE_DATA_SOURCE`` setting.

    Returns:
        A loaded ``fastf1.core.Session``, or an ``OpenF1Session`` with the same shape.
    """
    source = (source or settings.data_source).lower()
    if source not in DATA_SOURCES:
        raise ValueError(f"unknown data source {source!r}; choose from {', '.join(DATA_SOURCES)}")
    if source == "openf1":
        from ai_race_engineer.data.openf1 import load_openf1_session

        return load_openf1_session(year, circuit, session_type)

    import fastf1
    from fastf1.exceptions import DataNotLoadedError

    _enable_cache(cache_dir)
    session = fastf1.get_session(year, circuit, session_type)
    session.load(laps=True, telemetry=with_telemetry, weather=True, messages=True)
    # FastF1 logs download failures as warnings and returns a session with no laps; the
    # first access then raises an error that says nothing about the network. Say it here.
    try:
        session.laps  # noqa: B018 — touching the property is the check
    except DataNotLoadedError as exc:
        raise RuntimeError(
            f"FastF1 could not download {year} {circuit} ({session_type}) and it is not in the "
            "local cache. The F1 timing service (livetiming.formula1.com) may be unreachable: "
            "check your connection or VPN, or try again later. Since October 2026 it also needs "
            "an F1TV login; RACE_DATA_SOURCE=openf1 (or --source openf1) uses free data instead."
        ) from exc
    return session


@lru_cache(maxsize=8)
def _cached_session(year: int, circuit: str, session_type: str, source: str):
    return load_session(year, circuit, session_type, source=source)


def cached_session(year: int, circuit: str, session_type: str = "R"):
    """``load_session``, kept in memory. Loading takes seconds even from the disk cache.

    Shared by both MCP servers, so asking the data server and the strategy server about
    the same race loads it once per process, not once per tool call.
    """
    return _cached_session(
        year, circuit.strip().lower(), session_type.strip().upper(), settings.data_source
    )


def _driver_laps(session, driver: str) -> pd.DataFrame:
    """Laps for one driver, tolerant of FastF1's API rename across 3.x."""
    laps = session.laps
    if hasattr(laps, "pick_drivers"):
        return laps.pick_drivers(driver)
    return laps.pick_driver(driver)  # FastF1 < 3.4


def get_stints(session, driver: str) -> list[Stint]:
    """Extract stints for one driver: compound, lap range, length."""
    laps = _driver_laps(session, driver)
    if laps.empty:
        raise ValueError(f"no laps found for driver {driver!r}")

    stints: list[Stint] = []
    grouped = laps.groupby("Stint")

    for stint_number, group in grouped:
        compound = group["Compound"].iloc[0]
        if pd.isna(compound):
            compound = "UNKNOWN"
        start = int(group["LapNumber"].min())
        end = int(group["LapNumber"].max())
        stints.append(
            Stint(
                driver=driver,
                stint_number=int(stint_number),
                compound=str(compound),
                start_lap=start,
                end_lap=end,
                n_laps=len(group),
            )
        )

    return sorted(stints, key=lambda s: s.start_lap)


def race_distance_laps(session) -> int:
    """Scheduled race distance in laps, the same for every driver.

    FastF1 exposes it as ``session.total_laps``. Older versions and some sessions lack it;
    then the most laps anyone completed (the winner's count) is the best available proxy.
    Never a single driver's own lap count: a car that retires on lap 40 of 70 did not burn
    its whole fuel load by lap 40.
    """
    scheduled = getattr(session, "total_laps", None)
    try:
        if scheduled is not None and int(scheduled) > 0:
            return int(scheduled)
    except (TypeError, ValueError):
        pass
    if session.laps.empty:
        raise ValueError("session has no laps, so its race distance is unknown")
    return int(session.laps["LapNumber"].max())


def clean_laps_for_driver(
    session,
    driver: str,
    fuel_effect_s_per_kg: float | None = None,
    start_fuel_kg: float = RACE_START_FUEL_KG,
    fit_fuel_effect: bool = False,
) -> CleanLaps:
    """Clean and fuel-correct a driver's laps.

    Dropped: in-laps, out-laps, laps under any non-green track status, laps FastF1 flags
    as inaccurate, and laps with no recorded time.

    Fuel load is modelled as a linear burn from ``start_fuel_kg`` to zero across the
    scheduled race distance. That's an approximation — real consumption varies with
    lifting, safety cars and engine modes — but it removes the first-order effect, which
    is what matters for a degradation fit.
    """
    laps = _driver_laps(session, driver).copy()
    if laps.empty:
        raise ValueError(f"no laps found for driver {driver!r}")

    n_before = len(laps)
    total_laps = race_distance_laps(session)

    # Lap-within-stint, counted BEFORE any lap is dropped. Counting after filtering would
    # make a stint with dropped laps look younger than it is: the lap after a safety car
    # would get the age of the safety-car lap. 1-based, to match FastF1's TyreLife.
    laps["_age_in_stint"] = laps.groupby("Stint").cumcount() + 1

    # Drop laps with no time recorded.
    laps = laps[laps["LapTime"].notna()]

    # Drop in-laps and out-laps: both are dominated by the pit lane, not tyre pace.
    laps = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna()]

    # Green-flag running only. Anything else is a different race.
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"].astype(str) == TRACK_STATUS_CLEAR]

    # FastF1's own accuracy flag catches timing glitches and partial laps.
    if "IsAccurate" in laps.columns:
        laps = laps[laps["IsAccurate"]]

    if laps.empty:
        raise ValueError(
            f"every lap for {driver!r} was filtered out — likely a heavily "
            "safety-car-affected race, or the driver retired early"
        )

    lap_numbers = laps["LapNumber"].to_numpy(dtype=float)
    raw_times = laps["LapTime"].dt.total_seconds().to_numpy(dtype=float)

    # Tyre age. FastF1 gives TyreLife directly (it also knows when a set was used before);
    # fall back to lap-within-stint, counted above on the unfiltered laps.
    if "TyreLife" in laps.columns and laps["TyreLife"].notna().all():
        tyre_ages = laps["TyreLife"].to_numpy(dtype=float)
    else:
        tyre_ages = laps["_age_in_stint"].to_numpy(dtype=float)

    consumption = start_fuel_kg / max(total_laps, 1)
    fuel_remaining = np.maximum(start_fuel_kg - consumption * lap_numbers, 0.0)

    compounds = [str(c) for c in laps["Compound"].fillna("UNKNOWN")]

    # Fuel effect. The default is a single global constant; `fit_fuel_effect` estimates
    # it from this driver's own race instead (see models/fuel_effect.py).
    #
    # Fitting is opt-in rather than default because the estimator assumes ONE degradation
    # slope per compound, and that is violated whenever the same compound is run twice
    # under different track conditions — which biases the estimate. It is a real
    # improvement in principle and not yet reliable enough to be the default.
    estimate = None
    if fuel_effect_s_per_kg is not None:
        effect = fuel_effect_s_per_kg
    elif fit_fuel_effect:
        estimate = estimate_fuel_effect(raw_times, tyre_ages, fuel_remaining, compounds)
        effect = estimate.s_per_kg
    else:
        effect = DEFAULT_FUEL_EFFECT_S_PER_KG

    corrected = np.array(
        [
            fuel_corrected_lap_time(t, f, effect)
            for t, f in zip(raw_times, fuel_remaining, strict=True)
        ]
    )

    return CleanLaps(
        driver=driver,
        lap_numbers=lap_numbers,
        tyre_ages=tyre_ages,
        raw_times_s=raw_times,
        corrected_times_s=corrected,
        compounds=compounds,
        n_dropped=n_before - len(laps),
        fuel_remaining_kg=fuel_remaining,
        fuel_estimate=estimate,
    )


def session_summary(session) -> dict:
    """Compact session metadata for the agent's context."""
    event = session.event
    return {
        "year": int(event["EventDate"].year),
        "event_name": str(event["EventName"]),
        "circuit": str(event["Location"]),
        "session_type": str(session.name),
        "total_laps": int(session.laps["LapNumber"].max()) if not session.laps.empty else 0,
        "drivers": sorted(session.laps["Driver"].unique().tolist())
        if not session.laps.empty
        else [],
    }
