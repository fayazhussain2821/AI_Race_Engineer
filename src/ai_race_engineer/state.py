"""The shared race picture.

``RaceState`` is the blackboard: the fast loop writes to it every tick, the LangGraph
slow loop reads it, reasons, and writes recommendations back.
"""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class SessionMeta(TypedDict):
    year: int
    circuit: str
    session_type: str  # "R", "Q", "FP1", ...
    total_laps: int
    pit_loss_s: float  # circuit-specific pit lane time loss


class StintState(TypedDict):
    compound: Compound
    tyre_age_laps: int
    stint_start_lap: int
    deg_rate_s_per_lap: float | None  # None until enough clean laps to fit
    fit_confidence: float  # 0..1, from the regression's R²


class FuelState(TypedDict):
    remaining_kg: float
    consumption_kg_per_lap: float
    laps_of_fuel_remaining: float


class WeatherState(TypedDict):
    air_temp_c: float
    track_temp_c: float
    humidity_pct: float
    rainfall: bool


class RaceControlMsg(TypedDict):
    lap: int
    category: str  # "Flag", "SafetyCar", "Drs", ...
    message: str


class Strategy(TypedDict):
    """A candidate plan, scored."""

    description: str
    pit_laps: list[int]
    compounds: list[Compound]
    expected_finish_time_s: float
    expected_position: int
    confidence: float


class RaceState(TypedDict):
    session: SessionMeta
    lap: int
    stint: StintState
    fuel: FuelState
    gaps: dict[str, float]  # driver code -> gap in seconds (negative = ahead of us)
    weather: WeatherState
    flags: list[RaceControlMsg]
    hypotheses: list[Strategy]
    messages: Annotated[list, add_messages]
