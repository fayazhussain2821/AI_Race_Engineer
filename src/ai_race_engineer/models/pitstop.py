"""Pit strategy arithmetic: undercut, overcut, and optimal stop lap.

All pure functions over the degradation model. No LLM — the agent layer calls these
and reasons about the numbers, it does not invent them.
"""

from dataclasses import dataclass

from ai_race_engineer.models.tyre import DegradationFit

# Typical pit lane time loss by circuit, in seconds. Calibrate from real data —
# these move with pit lane length and speed limits.
DEFAULT_PIT_LOSS_S = 22.0


# How far ahead to look when asking "how long would the rival have to stay out?".
MAX_UNDERCUT_WINDOW_LAPS = 20


@dataclass(frozen=True)
class UndercutResult:
    """Outcome of attempting an undercut against a rival."""

    net_gain_s: float  # positive = we come out ahead once both have stopped
    works: bool
    # How many laps the rival would have to stay out for the undercut to work:
    # 0 if it already works, None if it would not work within MAX_UNDERCUT_WINDOW_LAPS.
    rival_must_stay_out_laps: int | None


def _undercut_gain(
    our_fresh: DegradationFit,
    rival_current: DegradationFit,
    rival_fresh: DegradationFit,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    pit_loss_s: float,
    out_lap_penalty_s: float,
    laps_before_rival_stops: int,
) -> float:
    """Net time gained once both cars have stopped. Positive means we emerge ahead.

    Compare both cars over the same window: the ``n`` laps until the rival stops, plus
    the rival's out lap. Both cars pay a pit stop and a cold out lap inside that window,
    so those terms cancel; they are written out so that cancellation is visible rather
    than assumed. What is left is the undercut itself: ``n`` laps of fresh tyres against
    old ones, minus the gap we started behind.
    """
    n = laps_before_rival_stops

    # Us: box now, then n + 1 laps on fresh tyres (ages 0..n).
    our_time = pit_loss_s + out_lap_penalty_s + our_fresh.cumulative_time(n + 1)

    # Rival: n more laps on worn tyres, then their own stop and out lap on fresh tyres.
    rival_time = (
        rival_current.cumulative_time(n, start_age=rival_tyre_age)
        + pit_loss_s
        + out_lap_penalty_s
        + rival_fresh.predicted_lap_time(0)
    )

    return rival_time - our_time - gap_to_rival_s


def undercut_delta(
    our_fresh: DegradationFit,
    rival_current: DegradationFit,
    rival_tyre_age: int,
    gap_to_rival_s: float,
    pit_loss_s: float = DEFAULT_PIT_LOSS_S,
    out_lap_penalty_s: float = 1.5,
    laps_before_rival_stops: int = 2,
    rival_fresh: DegradationFit | None = None,
) -> UndercutResult:
    """Model an undercut: we stop now, the rival stops ``laps_before_rival_stops`` later.

    Args:
        our_fresh: Degradation fit for the compound we'd fit.
        rival_current: The rival's current-stint fit.
        rival_tyre_age: How old the rival's tyres are now.
        gap_to_rival_s: Our gap to them. Positive means they are ahead of us.
        pit_loss_s: Circuit pit lane loss. Paid by both cars, so it cancels.
        out_lap_penalty_s: Cold-tyre penalty on the out lap. Also paid by both.
        laps_before_rival_stops: How long they stay out after we box. At least 1.
        rival_fresh: The compound the rival switches to. Defaults to ours.

    Returns:
        Net gain in seconds once both have stopped (positive means we emerge ahead),
        and how long the rival would need to stay out for it to work.
    """
    if laps_before_rival_stops < 1:
        raise ValueError(
            "laps_before_rival_stops must be at least 1 — otherwise it is not an undercut"
        )
    rival_fresh = rival_fresh or our_fresh

    def gain(n: int) -> float:
        return _undercut_gain(
            our_fresh,
            rival_current,
            rival_fresh,
            rival_tyre_age,
            gap_to_rival_s,
            pit_loss_s,
            out_lap_penalty_s,
            n,
        )

    net_gain = gain(laps_before_rival_stops)
    if net_gain > 0:
        must_stay_out: int | None = 0
    else:
        must_stay_out = next(
            (
                n
                for n in range(laps_before_rival_stops + 1, MAX_UNDERCUT_WINDOW_LAPS + 1)
                if gain(n) > 0
            ),
            None,
        )

    return UndercutResult(
        net_gain_s=net_gain,
        works=net_gain > 0,
        rival_must_stay_out_laps=must_stay_out,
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
