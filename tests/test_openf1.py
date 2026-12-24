"""OpenF1 records -> FastF1-shaped laps. Fake payloads, no network."""

import pytest

from ai_race_engineer.data.openf1 import (
    OpenF1Error,
    build_laps_frame,
    find_meeting,
    non_green_laps,
)
from ai_race_engineer.data.session import clean_laps_for_driver, get_stints

DRIVERS = [{"driver_number": 1, "name_acronym": "VER"}, {"driver_number": 4, "name_acronym": "NOR"}]


def _laps(number, n, base=66.0, deg=0.1, slow=None, pit_out=()):
    out = []
    for lap in range(1, n + 1):
        duration = base + deg * lap
        if slow and lap in slow:
            duration *= 1.2
        out.append(
            {
                "driver_number": number,
                "lap_number": lap,
                "lap_duration": duration,
                "is_pit_out_lap": lap in pit_out,
            }
        )
    return out


STINTS = [
    {
        "driver_number": 1,
        "stint_number": 1,
        "compound": "MEDIUM",
        "lap_start": 1,
        "lap_end": 20,
        "tyre_age_at_start": 0,
    },
    {
        "driver_number": 1,
        "stint_number": 2,
        "compound": "HARD",
        "lap_start": 21,
        "lap_end": 40,
        "tyre_age_at_start": 3,
    },
]


def test_safety_car_laps_include_the_restart_lap():
    rc = [
        {"category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "lap_number": 10, "date": "a"},
        {
            "category": "SafetyCar",
            "message": "SAFETY CAR IN THIS LAP",
            "lap_number": 12,
            "date": "b",
        },
    ]
    assert non_green_laps(rc, 50) == {10, 11, 12, 13}


def test_vsc_and_red_flag_are_non_green():
    rc = [
        {
            "category": "SafetyCar",
            "message": "VIRTUAL SAFETY CAR DEPLOYED",
            "lap_number": 5,
            "date": "a",
        },
        {
            "category": "SafetyCar",
            "message": "VIRTUAL SAFETY CAR ENDING",
            "lap_number": 6,
            "date": "b",
        },
        {"category": "Flag", "flag": "RED", "message": "RED FLAG", "lap_number": 30, "date": "c"},
    ]
    assert non_green_laps(rc, 50) == {5, 6, 30, 31, 32}


def test_unended_safety_car_runs_to_the_flag():
    rc = [
        {"category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "lap_number": 48, "date": "a"}
    ]
    assert non_green_laps(rc, 50) == {48, 49, 50}


def test_frame_marks_pit_laps_tyre_age_and_slow_laps():
    laps = _laps(1, 40, slow={15}, pit_out={21})
    pits = [{"driver_number": 1, "lap_number": 20}]
    frame = build_laps_frame(laps, STINTS, pits, [], DRIVERS).set_index("LapNumber")

    assert not frame.loc[1, "IsAccurate"]  # standing start
    assert not frame.loc[15, "IsAccurate"]  # 20% slow: traffic, yellow, damage
    assert frame.loc[14, "IsAccurate"]
    assert frame["PitInTime"].notna()[20] and frame["PitOutTime"].notna()[21]
    assert frame.loc[21, "Compound"] == "HARD"
    assert frame.loc[21, "TyreLife"] == 4  # used set: 3 laps old at the start
    assert frame.loc[5, "TyreLife"] == 5


def test_frame_feeds_the_existing_cleaning_code():
    """The point of the adapter: FastF1-shaped data, so nothing downstream changes."""

    class _Session:
        def __init__(self, frame):
            from ai_race_engineer.data.openf1 import _Laps

            self.laps = _Laps(frame)
            self.total_laps = 40

    pits = [{"driver_number": 1, "lap_number": 20}]
    frame = build_laps_frame(_laps(1, 40, pit_out={21}), STINTS, pits, [], DRIVERS)
    session = _Session(frame)

    stints = get_stints(session, "VER")
    clean = clean_laps_for_driver(session, "VER")

    assert [(s.compound, s.start_lap, s.end_lap) for s in stints] == [
        ("MEDIUM", 1, 20),
        ("HARD", 21, 40),
    ]
    assert 1 not in clean.lap_numbers and 20 not in clean.lap_numbers
    assert 21 not in clean.lap_numbers
    assert len(clean) == 37


MEETINGS = [
    {
        "meeting_key": 1,
        "meeting_name": "Pre-Season Testing",
        "country_name": "Bahrain",
        "location": "Sakhir",
        "circuit_short_name": "Sakhir",
    },
    {
        "meeting_key": 2,
        "meeting_name": "Bahrain Grand Prix",
        "country_name": "Bahrain",
        "location": "Sakhir",
        "circuit_short_name": "Sakhir",
    },
    {
        "meeting_key": 3,
        "meeting_name": "Austrian Grand Prix",
        "country_name": "Austria",
        "location": "Spielberg",
        "circuit_short_name": "Spielberg",
    },
]


def test_find_meeting_prefers_the_grand_prix_over_testing():
    assert find_meeting(MEETINGS, "bahrain")["meeting_key"] == 2
    assert find_meeting(MEETINGS, "Spielberg")["meeting_key"] == 3


def test_find_meeting_lists_events_when_nothing_matches():
    with pytest.raises(OpenF1Error, match="Austrian Grand Prix"):
        find_meeting(MEETINGS, "Monaco")
