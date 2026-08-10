"""F1 data MCP server over FastF1.

Phase 1 target. Stubbed here so the tool surface is agreed before the plumbing is
written — the tool schema is the part that determines whether the agent works.

Run directly:
    uv run python -m ai_race_engineer.mcp_servers.f1_data
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("f1-data")


@mcp.tool()
def get_session(year: int, circuit: str, session_type: str = "R") -> dict:
    """Load an F1 session and return its metadata.

    Args:
        year: Season, 2018 or later (FastF1 telemetry coverage starts in 2018).
        circuit: Circuit or event name, e.g. "Austria".
        session_type: "R", "Q", "S", "FP1", "FP2", "FP3".
    """
    raise NotImplementedError("Phase 1: wire up fastf1.get_session with an on-disk cache")


@mcp.tool()
def get_stints(year: int, circuit: str, driver: str) -> dict:
    """Per-stint compound, tyre age, and lap range for one driver."""
    raise NotImplementedError("Phase 1")


@mcp.tool()
def get_clean_laps(year: int, circuit: str, driver: str) -> dict:
    """Fuel-corrected lap times with SC/VSC/in/out/traffic laps removed.

    This is the single most accuracy-critical tool in the project — every degradation
    fit downstream depends on the cleaning being right.
    """
    raise NotImplementedError("Phase 1")


@mcp.tool()
def compare_drivers(year: int, circuit: str, driver_a: str, driver_b: str) -> dict:
    """Lap-by-lap delta between two drivers, split into pace and fuel components."""
    raise NotImplementedError("Phase 1")


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
