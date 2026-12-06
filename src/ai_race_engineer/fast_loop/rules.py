"""Threshold rules.

Anything with a fixed correct answer lives here rather than in a prompt. If it can be a
rule, it should not be a model call.
"""

from dataclasses import dataclass
from typing import Literal

from ai_race_engineer.state import RaceState

Severity = Literal["info", "warn", "critical"]

DRS_RANGE_S = 1.0
FUEL_MARGIN_LAPS = 1.0


@dataclass(frozen=True)
class Alert:
    severity: Severity
    code: str
    message: str  # already in radio register — short, no preamble


def evaluate_rules(state: RaceState) -> list[Alert]:
    """Run every rule against the current state. Pure, allocation-light, no I/O."""
    alerts: list[Alert] = []

    laps_remaining = state["session"]["total_laps"] - state["lap"]

    # Fuel
    fuel_laps = state["fuel"]["laps_of_fuel_remaining"]
    if fuel_laps < laps_remaining - FUEL_MARGIN_LAPS:
        deficit = laps_remaining - fuel_laps
        alerts.append(
            Alert("critical", "FUEL_SHORT", f"Fuel short by {deficit:.1f} laps. Lift and coast.")
        )

    # DRS threat / opportunity
    for driver, gap in state["gaps"].items():
        if 0 < gap <= DRS_RANGE_S:
            alerts.append(Alert("warn", "DRS_THREAT", f"{driver} within DRS, {gap:.1f}."))
        elif -DRS_RANGE_S <= gap < 0:
            alerts.append(Alert("info", "DRS_CHANCE", f"DRS on {driver}, {abs(gap):.1f}."))

    # Race control
    for msg in state["flags"]:
        if msg["category"] == "SafetyCar":
            # A safety car makes a stop cheap, but whether to take it is strategy: it depends
            # on tyre age, the stops already made and what rivals do. The fast loop raises it;
            # the strategist decides. "Box this lap" every time would be a rule pretending to
            # be a decision (wrong, for one, if we pitted two laps ago).
            alerts.append(
                Alert("critical", "SAFETY_CAR", "Safety car. Cheap stop on, call coming.")
            )

    return alerts
