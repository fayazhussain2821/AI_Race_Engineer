"""Strategy MCP server — deterministic maths, zero LLM.

Every tool takes a race, drivers and **stint numbers**, and looks the fitted degradation up
itself. None of them accepts a lap time or a degradation rate as an argument: those used to
be typed in by the LLM from an earlier tool result, which invited transcription errors and
threw away whether the fit could be trusted (see ``ai_race_engineer.grounded``).

Each answer comes with a range computed across the 95% intervals of the fits it used, the
fits themselves, and the assumptions (pit loss, gap). Untrusted fits are always refused, with the
reason. There is no override here: an LLM given one used it and reported the result as a call.

Run directly:
    uv run python -m ai_race_engineer.mcp_servers.strategy
"""

import logging

from mcp.server.fastmcp import FastMCP

from ai_race_engineer import grounded
from ai_race_engineer.analysis import analyse_driver
from ai_race_engineer.data.session import cached_session, race_distance_laps, session_summary
from ai_race_engineer.strategy_report import pit_loss_for

mcp = FastMCP("race-strategy")

CROSSOVER_MAX_LAPS = 60  # fixed, so the agent cannot shorten the search and miss the answer


def _analysis(year: int, circuit: str, driver: str, session_type: str):
    return analyse_driver(cached_session(year, circuit, session_type), driver)


def _pit_loss(session, override: float | None) -> float:
    """The caller's figure if given, else the circuit's — looked up by the venue FastF1
    reports ("Spielberg"), not by whatever name the caller used to load it ("Austria")."""
    return override if override is not None else pit_loss_for(session_summary(session)["circuit"])


def _safely(compute) -> dict:
    """A refused or impossible request comes back as a reason, not a stack trace."""
    try:
        return compute()
    except grounded.FitUnavailable as exc:
        return {"error": "fit unavailable", "reason": str(exc)}
    except ValueError as exc:
        return {"error": "invalid request", "reason": str(exc)}


@mcp.tool()
def tyre_crossover(
    year: int,
    circuit: str,
    driver_a: str,
    stint_a: int,
    driver_b: str,
    stint_b: int,
    session_type: str = "R",
) -> dict:
    """Stint length past which the compound that is slower when new becomes quicker overall.

    Compares two fitted stints, e.g. VER stint 1 (MEDIUM) against VER stint 2 (HARD). Get the
    stint numbers from ``get_degradation`` first. ``summary`` states the best estimate in words;
    the ends of ``crossover_range`` are not estimates.
    """
    return _safely(
        lambda: grounded.crossover(
            _analysis(year, circuit, driver_a, session_type),
            stint_a,
            _analysis(year, circuit, driver_b, session_type),
            stint_b,
            max_laps=CROSSOVER_MAX_LAPS,
        )
    )


@mcp.tool()
def simulate_undercut(
    year: int,
    circuit: str,
    driver: str,
    fresh_stint: int,
    rival: str,
    rival_stint: int,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    laps_before_rival_stops: int = 2,
    pit_loss_s: float | None = None,
    session_type: str = "R",
) -> dict:
    """Would an undercut on ``rival`` work? We box now, the rival boxes a few laps later.

    Args:
        fresh_stint: The ``driver`` stint whose fit models the fresh tyres we would fit.
        rival_stint: The rival's current stint.
        rival_tyre_age: How old the rival's tyres are now, in laps.
        gap_to_rival_s: Our gap to them. Positive means they are ahead.
        pit_loss_s: Pit lane loss. Defaults to the circuit's figure.

    Returns the net gain once both have stopped, its range across the fits' intervals, and a
    verdict that is "works" or "fails" only if it holds across that whole range.
    """
    session = cached_session(year, circuit, session_type)
    return _safely(
        lambda: grounded.undercut(
            analyse_driver(session, driver),
            fresh_stint,
            analyse_driver(session, rival),
            rival_stint,
            rival_tyre_age=rival_tyre_age,
            gap_to_rival_s=gap_to_rival_s,
            pit_loss_s=_pit_loss(session, pit_loss_s),
            laps_before_rival_stops=laps_before_rival_stops,
        )
    )


@mcp.tool()
def simulate_pit_window(
    year: int,
    circuit: str,
    driver: str,
    current_stint: int,
    fresh_stint: int,
    current_lap: int,
    current_tyre_age: int,
    pit_loss_s: float | None = None,
    session_type: str = "R",
) -> dict:
    """The stop lap that minimises remaining race time, with the range it moves across.

    Args:
        current_stint: The stint the driver is on now.
        fresh_stint: The stint whose fit models the tyres they would switch to.
        pit_loss_s: Pit lane loss. Defaults to the circuit's figure.
    """
    session = cached_session(year, circuit, session_type)
    return _safely(
        lambda: grounded.pit_window(
            analyse_driver(session, driver),
            current_stint,
            fresh_stint,
            current_lap=current_lap,
            current_tyre_age=current_tyre_age,
            total_laps=race_distance_laps(session),
            pit_loss_s=_pit_loss(session, pit_loss_s),
        )
    )


def main() -> None:
    logging.disable(logging.INFO)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
