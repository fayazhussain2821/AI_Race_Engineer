"""F1 data MCP server over FastF1.

Every tool here is deterministic — no LLM, no invention. The agent reasons about what
these return; it does not make numbers up.

Run directly:
    uv run python -m ai_race_engineer.mcp_servers.f1_data
"""

from mcp.server.fastmcp import FastMCP

from ai_race_engineer.analysis import analyse_driver, race_report
from ai_race_engineer.data.session import get_stints, load_session, session_summary

mcp = FastMCP("f1-data")

# Loading a session takes seconds even warm, so keep them around.
_session_cache: dict[tuple[int, str, str], object] = {}


def _get(year: int, circuit: str, session_type: str = "R"):
    key = (year, circuit.lower(), session_type.upper())
    if key not in _session_cache:
        _session_cache[key] = load_session(year, circuit, session_type)
    return _session_cache[key]


@mcp.tool()
def get_session_info(year: int, circuit: str, session_type: str = "R") -> dict:
    """Load an F1 session and return its metadata and driver list.

    Args:
        year: Season, 2018 or later (FastF1 coverage starts in 2018).
        circuit: Event or location name, e.g. "Austria", "Monza".
        session_type: "R" race, "Q" qualifying, "S" sprint, "FP1"/"FP2"/"FP3".
    """
    return session_summary(_get(year, circuit, session_type))


@mcp.tool()
def get_driver_stints(year: int, circuit: str, driver: str, session_type: str = "R") -> dict:
    """Per-stint compound, lap range and length for one driver.

    Args:
        driver: Three-letter code, e.g. "VER", "NOR", "LEC".
    """
    stints = get_stints(_get(year, circuit, session_type), driver)
    return {
        "driver": driver,
        "stints": [
            {
                "stint_number": s.stint_number,
                "compound": s.compound,
                "start_lap": s.start_lap,
                "end_lap": s.end_lap,
                "n_laps": s.n_laps,
            }
            for s in stints
        ],
    }


@mcp.tool()
def get_degradation(year: int, circuit: str, driver: str, session_type: str = "R") -> dict:
    """Fitted tyre degradation per stint for one driver.

    Lap times are cleaned (safety car, VSC, in/out and inaccurate laps removed) and
    fuel-corrected before fitting. Each stint reports a 95% interval on its degradation
    rate (``deg_ci95_s_per_lap``) and a ``trusted`` flag — a rate known only to within more
    than ±0.05 s/lap is too uncertain to drive a decision.
    """
    return analyse_driver(_get(year, circuit, session_type), driver).to_dict()


@mcp.tool()
def compare_drivers(year: int, circuit: str, drivers: list[str], session_type: str = "R") -> dict:
    """Stint-by-stint degradation comparison across several drivers.

    Args:
        drivers: Three-letter codes, e.g. ["VER", "NOR", "LEC"].
    """
    return race_report(_get(year, circuit, session_type), drivers)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
