"""Pit strategy arithmetic: undercut, overcut, and optimal stop lap.

All pure functions over the degradation model. No LLM — the agent layer calls these
and reasons about the numbers, it does not invent them.
"""

from dataclasses import dataclass

from ai_race_engineer.models.tyre import DegradationFit

# Typical pit lane time loss by circuit, in seconds. Calibrate from real data —
# these move with pit lane length and speed limits.
DEFAULT_PIT_LOSS_S = 22.0


@dataclass(frozen=True)
class UndercutResult:
    """Outcome of attempting an undercut against a rival."""

    net_gain_s: float  # positive = undercut works
    works: bool
    laps_to_clear: int  # laps of fresh-tyre advantage needed to emerge ahead


def undercut_delta(
    our_fresh: DegradationFit,
    rival_current: DegradationFit,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    pit_loss_s: float = DEFAULT_PIT_LOSS_S,
    out_lap_penalty_s: float = 1.5,
    laps_before_rival_stops: int = 2,
) -> UndercutResult:
    """Model an undercut: we stop now, the rival stops ``laps_before_rival_stops`` later.

    Args:
        our_fresh: Degradation fit for the compound we'd fit.
        rival_current: The rival's current-stint fit.
        rival_tyre_age: How old the rival's tyres are now.
        gap_to_rival_s: Our gap to them. Positive means they are ahead of us.
        pit_loss_s: Circuit pit lane loss.
        out_lap_penalty_s: Cold-tyre penalty on the out lap.
        laps_before_rival_stops: How long they stay out after we box.

    Returns:
        Net gain in seconds. Positive means we emerge ahead.
    """
    our_time = pit_loss_s + out_lap_penalty_s + our_fresh.cumulative_time(laps_before_rival_stops)
    rival_time = rival_current.cumulative_time(laps_before_rival_stops, start_age=rival_tyre_age)

    net_gain = rival_time - our_time - gap_to_rival_s

    # How many laps of pace advantage would close the remaining deficit.
    per_lap_advantage = rival_current.predicted_lap_time(
        rival_tyre_age
    ) - our_fresh.predicted_lap_time(0)
    laps_to_clear = (
        int(abs(net_gain) / per_lap_advantage) + 1 if per_lap_advantage > 0 and net_gain < 0 else 0
    )

    return UndercutResult(
        net_gain_s=net_gain,
        works=net_gain > 0,
        laps_to_clear=laps_to_clear,
    )


def optimal_stop_lap(
    current_fit: DegradationFit,
    fresh_fit: DegradationFit,
    current_lap: int,
    total_laps: int,
    current_tyre_age: int,
    pit_loss_s: float = DEFAULT_PIT_LOSS_S,
) -> tuple[int, float]:
    """Brute-force the stop lap that minimises total remaining race time.

    The search space is tiny (tens of laps), so exhaustive search beats anything clever
    and is far easier to verify.

    Returns:
        ``(best_lap, total_remaining_time_s)``.
    """
    if current_lap >= total_laps:
        raise ValueError("current_lap must be before total_laps")

    best_lap, best_time = current_lap, float("inf")

    for stop_lap in range(current_lap, total_laps):
        laps_before = stop_lap - current_lap
        laps_after = total_laps - stop_lap

        time_before = current_fit.cumulative_time(laps_before, start_age=current_tyre_age)
        time_after = fresh_fit.cumulative_time(laps_after)
        total = time_before + pit_loss_s + time_after

        if total < best_time:
            best_lap, best_time = stop_lap, total

    return best_lap, best_time
