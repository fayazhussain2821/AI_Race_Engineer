"""OpenF1 as a second data source, free and without a login.

Since October 2026, Formula 1's timing API (which FastF1 reads) needs an F1TV login.
OpenF1 (https://openf1.org) serves historical data from 2023 onwards for free, with no
account. This module downloads a race from it and dresses it up as a FastF1-like session,
so every downstream module (cleaning, fitting, strategy, evaluation) runs unchanged.

What FastF1 gives directly and OpenF1 does not, and how it is rebuilt here
--------------------------------------------------------------------------
* **Track status per lap.** Rebuilt from race-control messages: a lap counts as non-green
  from the lap a safety car or VSC is deployed until it ends (plus the restart lap after a
  full safety car), and around a red flag. Race control numbers laps by the leader, so a
  lapped car's flags can be off by a lap.
* **In-laps.** From the pit endpoint: the lap on which a car entered the pit lane.
* **FastF1's accuracy flag.** Not available. Lap 1 (standing start) and laps without a time
  are dropped, and so is any lap slower than 107% of the driver's median green lap — which
  also catches local yellow flags, traffic and damage that FastF1's flag would partly keep.

Because cleaning differs, results are not identical to FastF1's. ``race-engineer analyse
--source openf1`` on a race that is also in the FastF1 cache shows how close they are.

Responses are cached on disk (``<cache>/openf1/``) and requests are paced, to stay well
inside the free tier's rate limit.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ai_race_engineer.config import settings

API = "https://api.openf1.org/v1"
SESSION_NAMES = {"R": "Race", "S": "Sprint", "Q": "Qualifying", "SQ": "Sprint Qualifying"}
REQUEST_PAUSE_S = 0.5  # well under the free tier's few-requests-per-second limit
SLOW_LAP_FACTOR = 1.07  # drop laps slower than this multiple of the driver's median


class OpenF1Error(RuntimeError):
    """OpenF1 could not provide the requested session."""


# =============================================================================
# HTTP, with an on-disk cache
# =============================================================================


def _cache_dir() -> Path:
    return settings.fastf1_cache_dir / "openf1"


def _get(endpoint: str, **params) -> list[dict]:
    """GET one endpoint, from the disk cache when possible."""
    key = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = _cache_dir() / endpoint / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())

    import httpx

    for attempt in range(4):
        response = httpx.get(f"{API}/{endpoint}", params=params, timeout=60)
        if response.status_code == 429:  # rate limited: back off and retry
            time.sleep(2 * (attempt + 1))
            continue
        if response.status_code == 401:
            # OpenF1 closes its free tier while an F1 session is live (from shortly before it
            # starts until shortly after it ends); historical data is free the rest of the time.
            raise OpenF1Error(
                "OpenF1 refused the request (401). Its free access is paused while an F1 "
                "session is running; try again about 30 minutes after the session ends."
            )
        if response.status_code == 404:  # OpenF1 answers "no results" with 404
            data: list[dict] = []
            break
        response.raise_for_status()
        data = response.json()
        break
    else:
        raise OpenF1Error(f"OpenF1 kept rate-limiting {endpoint}; try again in a minute")
    time.sleep(REQUEST_PAUSE_S)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


# =============================================================================
# Finding the session
# =============================================================================


def find_meeting(meetings: list[dict], query: str) -> dict:
    """The meeting whose name, country, location or circuit contains ``query``."""
    needle = query.strip().casefold()
    fields = ("meeting_name", "country_name", "location", "circuit_short_name")
    matches = [
        m
        for m in meetings
        if not m.get("is_cancelled")
        and any(needle in str(m.get(f, "")).casefold() for f in fields)
    ]
    if not matches:
        names = ", ".join(sorted({str(m.get("meeting_name")) for m in meetings}))
        raise OpenF1Error(f"no {query!r} event found; events are: {names}")
    # Prefer a Grand Prix over testing when both match (e.g. "Bahrain").
    matches.sort(key=lambda m: "testing" in str(m.get("meeting_name", "")).casefold())
    return matches[0]


# =============================================================================
# Turning OpenF1 records into a FastF1-shaped laps table
# =============================================================================


def non_green_laps(race_control: list[dict], last_lap: int) -> set[int]:
    """Laps run under a safety car, a VSC or around a red flag."""
    laps: set[int] = set()
    sc_start: int | None = None
    vsc_start: int | None = None
    for msg in sorted(race_control, key=lambda m: m.get("date") or ""):
        lap = msg.get("lap_number")
        if lap is None:
            continue
        text = str(msg.get("message", "")).upper()
        category = msg.get("category")
        if category == "SafetyCar":
            if "VIRTUAL" in text:
                if "DEPLOYED" in text:
                    vsc_start = lap
                elif "ENDING" in text and vsc_start is not None:
                    laps.update(range(vsc_start, lap + 1))
                    vsc_start = None
            else:
                if "DEPLOYED" in text:
                    sc_start = lap
                elif "IN THIS LAP" in text and sc_start is not None:
                    laps.update(range(sc_start, lap + 2))  # plus the restart lap
                    sc_start = None
        elif category == "Flag" and str(msg.get("flag", "")).upper() == "RED":
            laps.update(range(lap, lap + 3))
    for start in (sc_start, vsc_start):  # never ended: assume to the flag
        if start is not None:
            laps.update(range(start, last_lap + 1))
    return laps


def build_laps_frame(
    laps: list[dict],
    stints: list[dict],
    pits: list[dict],
    race_control: list[dict],
    drivers: list[dict],
) -> pd.DataFrame:
    """One row per driver-lap, with the columns the rest of the project reads from FastF1."""
    acronym = {d["driver_number"]: d["name_acronym"] for d in drivers}
    pit_laps = {(p["driver_number"], p["lap_number"]) for p in pits if p.get("lap_number")}
    last_lap = max((lap["lap_number"] for lap in laps), default=0)
    yellow = non_green_laps(race_control, last_lap)

    stint_rows: dict[int, list[dict]] = {}
    for s in stints:
        stint_rows.setdefault(s["driver_number"], []).append(s)

    rows = []
    for lap in laps:
        number = lap["driver_number"]
        if number not in acronym:
            continue
        n = lap["lap_number"]
        stint = next(
            (
                s
                for s in stint_rows.get(number, [])
                if s.get("lap_start") is not None
                and s["lap_start"] <= n <= (s.get("lap_end") or n)
            ),
            None,
        )
        duration = lap.get("lap_duration")
        rows.append(
            {
                "Driver": acronym[number],
                "LapNumber": n,
                "LapTime": pd.to_timedelta(duration, unit="s") if duration else pd.NaT,
                "PitOutTime": pd.Timedelta(0) if lap.get("is_pit_out_lap") else pd.NaT,
                "PitInTime": pd.Timedelta(0) if (number, n) in pit_laps else pd.NaT,
                "TrackStatus": "4" if n in yellow else "1",
                "IsAccurate": bool(duration) and n > 1,
                "Stint": stint["stint_number"] if stint else None,
                "Compound": (stint.get("compound") or "UNKNOWN") if stint else "UNKNOWN",
                "TyreLife": (
                    (stint.get("tyre_age_at_start") or 0) + (n - stint["lap_start"]) + 1
                    if stint
                    else None
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    # Stand-in for FastF1's accuracy flag: drop laps far off the driver's green-flag pace.
    green = frame["IsAccurate"] & (frame["TrackStatus"] == "1") & frame["PitInTime"].isna()
    green &= frame["PitOutTime"].isna()
    seconds = frame["LapTime"].dt.total_seconds()
    medians = seconds[green].groupby(frame["Driver"][green]).median()
    limit = frame["Driver"].map(medians) * SLOW_LAP_FACTOR
    frame.loc[seconds > limit, "IsAccurate"] = False
    return frame.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


# =============================================================================
# The session object
# =============================================================================


class _Laps(pd.DataFrame):
    """FastF1's Laps exposes ``pick_drivers``; so does this."""

    @property
    def _constructor(self):
        return _Laps

    def pick_drivers(self, driver):
        return self[self["Driver"] == driver]


@dataclass
class OpenF1Session:
    """The parts of a FastF1 session this project uses."""

    laps: pd.DataFrame
    event: dict
    name: str
    total_laps: int


def load_openf1_session(year: int, circuit: str, session_type: str = "R") -> OpenF1Session:
    session_name = SESSION_NAMES.get(session_type.upper(), session_type)
    meeting = find_meeting(_get("meetings", year=year), circuit)
    sessions = _get("sessions", meeting_key=meeting["meeting_key"], session_name=session_name)
    if not sessions:
        raise OpenF1Error(f"{meeting['meeting_name']} {year} has no {session_name} session")
    key = sessions[0]["session_key"]

    frame = build_laps_frame(
        laps=_get("laps", session_key=key),
        stints=_get("stints", session_key=key),
        pits=_get("pit", session_key=key),
        race_control=_get("race_control", session_key=key),
        drivers=_get("drivers", session_key=key),
    )
    if frame.empty:
        raise OpenF1Error(f"OpenF1 has no lap data for {year} {meeting['meeting_name']}")
    return OpenF1Session(
        laps=_Laps(frame),
        event={
            "EventDate": pd.Timestamp(meeting["date_start"]),
            "EventName": meeting["meeting_name"],
            "Location": meeting.get("location") or meeting.get("circuit_short_name", ""),
        },
        name=session_name,
        total_laps=int(frame["LapNumber"].max()),
    )
