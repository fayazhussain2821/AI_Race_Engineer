"""Lap cleaning against a fake FastF1 session. No network, no cache."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ai_race_engineer.data.session import (
    RACE_START_FUEL_KG,
    clean_laps_for_driver,
    race_distance_laps,
)


class _Laps(pd.DataFrame):
    """Just enough of fastf1.core.Laps for the cleaning code."""

    @property
    def _constructor(self):
        return _Laps

    def pick_drivers(self, driver):
        return self[self["Driver"] == driver]


class _Session:
    def __init__(self, laps: pd.DataFrame, total_laps=None):
        self.laps = _Laps(laps)
        if total_laps is not None:
            self.total_laps = total_laps


def _laps(driver, n, start=1, stint=1, tyre_life=True, status="1"):
    numbers = np.arange(start, start + n)
    return pd.DataFrame(
        {
            "Driver": driver,
            "LapNumber": numbers,
            "LapTime": [timedelta(seconds=90 + 0.01 * i) for i in range(n)],
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
            "TrackStatus": status,
            "IsAccurate": True,
            "Stint": stint,
            "Compound": "MEDIUM",
            "TyreLife": numbers - start + 1 if tyre_life else np.nan,
        }
    )


def test_race_distance_prefers_the_scheduled_length():
    session = _Session(_laps("VER", 30), total_laps=71)
    assert race_distance_laps(session) == 71


def test_race_distance_falls_back_to_the_longest_runner():
    laps = pd.concat([_laps("VER", 70), _laps("SAR", 40)])
    assert race_distance_laps(_Session(laps)) == 70


def test_retired_driver_burns_fuel_over_the_race_not_their_own_laps():
    """A car out on lap 20 of 50 still has fuel left on lap 20."""
    laps = pd.concat([_laps("VER", 50), _laps("SAR", 20)])
    clean = clean_laps_for_driver(_Session(laps, total_laps=50), "SAR")

    fuel_at_lap_20 = clean.fuel_remaining_kg[clean.lap_numbers == 20][0]
    assert fuel_at_lap_20 == pytest.approx(RACE_START_FUEL_KG * (1 - 20 / 50))
    assert fuel_at_lap_20 > 0


def test_fallback_tyre_age_counts_dropped_laps():
    """Without TyreLife, a lap dropped mid-stint must still age the tyres."""
    laps = _laps("VER", 10, tyre_life=False)
    laps.loc[laps["LapNumber"] == 5, "TrackStatus"] = "4"  # safety car on lap 5
    clean = clean_laps_for_driver(_Session(laps, total_laps=10), "VER")

    ages = dict(zip(clean.lap_numbers, clean.tyre_ages, strict=True))
    assert 5 not in ages
    assert ages[4] == 4
    assert ages[6] == 6  # not 5: the safety-car lap still wore the tyres


def test_fallback_tyre_age_restarts_each_stint():
    laps = pd.concat(
        [_laps("VER", 5, tyre_life=False), _laps("VER", 5, start=6, stint=2, tyre_life=False)]
    )
    clean = clean_laps_for_driver(_Session(laps, total_laps=10), "VER")

    assert list(clean.tyre_ages) == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
