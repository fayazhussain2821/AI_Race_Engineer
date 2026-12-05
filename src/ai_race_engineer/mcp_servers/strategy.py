"""Strategy MCP server — pure math, zero LLM.

Because there is no model in here, this server can be unit-tested against known races
and debugged standalone in Claude Desktop or Claude Code.

Run directly:
    uv run python -m ai_race_engineer.mcp_servers.strategy
"""

from mcp.server.fastmcp import FastMCP

from ai_race_engineer.models.pitstop import (
    DEFAULT_PIT_LOSS_S,
    optimal_stop_lap,
    undercut_delta,
)
from ai_race_engineer.models.tyre import DegradationFit, compound_crossover_lap

mcp = FastMCP("race-strategy")


def _fit(base_pace_s: float, deg_rate_s_per_lap: float) -> DegradationFit:
    """Build a fit from the two parameters the agent actually reasons about."""
    return DegradationFit(
        base_pace_s=base_pace_s,
        deg_rate_s_per_lap=deg_rate_s_per_lap,
        curvature_s_per_lap2=0.0,
        r_squared=1.0,
        n_laps=0,
    )


@mcp.tool()
def tyre_crossover(
    soft_base_s: float,
    soft_deg_s_per_lap: float,
    hard_base_s: float,
    hard_deg_s_per_lap: float,
    max_laps: int = 60,
) -> dict:
    """Find the stint length at which the harder compound becomes cumulatively quicker.

    Args:
        soft_base_s: Softer compound lap time at zero tyre age.
        soft_deg_s_per_lap: Softer compound degradation rate.
        hard_base_s: Harder compound lap time at zero tyre age.
        hard_deg_s_per_lap: Harder compound degradation rate.
        max_laps: Search horizon.
    """
    soft = _fit(soft_base_s, soft_deg_s_per_lap)
    hard = _fit(hard_base_s, hard_deg_s_per_lap)
    crossover = compound_crossover_lap(soft, hard, max_laps=max_laps)
    return {
        "crossover_lap": crossover,
        "interpretation": (
            f"The harder compound is quicker overall for stints longer than {crossover} laps."
            if crossover
            else f"The softer compound stays quicker for all stints up to {max_laps} laps."
        ),
    }


@mcp.tool()
def simulate_undercut(
    our_fresh_base_s: float,
    our_fresh_deg_s_per_lap: float,
    rival_base_s: float,
    rival_deg_s_per_lap: float,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    pit_loss_s: float = DEFAULT_PIT_LOSS_S,
    laps_before_rival_stops: int = 2,
) -> dict:
    """Model an undercut: we box now, the rival boxes a few laps later.

    Returns the net gain in seconds once both have stopped. Positive means we emerge
    ahead. ``rival_must_stay_out_laps`` says how long the rival would have to stay out
    for it to work (0 = it already works, null = not within 20 laps).
    """
    result = undercut_delta(
        our_fresh=_fit(our_fresh_base_s, our_fresh_deg_s_per_lap),
        rival_current=_fit(rival_base_s, rival_deg_s_per_lap),
        rival_tyre_age=rival_tyre_age,
        gap_to_rival_s=gap_to_rival_s,
        pit_loss_s=pit_loss_s,
        laps_before_rival_stops=laps_before_rival_stops,
    )
    return {
        "net_gain_s": round(result.net_gain_s, 3),
        "works": result.works,
        "rival_must_stay_out_laps": result.rival_must_stay_out_laps,
    }


@mcp.tool()
def simulate_pit_window(
    current_base_s: float,
    current_deg_s_per_lap: float,
    fresh_base_s: float,
    fresh_deg_s_per_lap: float,
    current_lap: int,
    total_laps: int,
    current_tyre_age: int,
    pit_loss_s: float = DEFAULT_PIT_LOSS_S,
) -> dict:
    """Find the stop lap that minimises total remaining race time."""
    best_lap, total_time = optimal_stop_lap(
        current_fit=_fit(current_base_s, current_deg_s_per_lap),
        fresh_fit=_fit(fresh_base_s, fresh_deg_s_per_lap),
        current_lap=current_lap,
        total_laps=total_laps,
        current_tyre_age=current_tyre_age,
        pit_loss_s=pit_loss_s,
    )
    return {
        "optimal_stop_lap": best_lap,
        "total_remaining_time_s": round(total_time, 2),
        "laps_from_now": best_lap - current_lap,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
