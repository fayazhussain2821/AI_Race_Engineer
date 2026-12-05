import pytest

from ai_race_engineer.models.pitstop import optimal_stop_lap, undercut_delta
from ai_race_engineer.models.tyre import DegradationFit


def fit(base: float, deg: float) -> DegradationFit:
    return DegradationFit(base, deg, 0.0, 1.0, 20)


def test_undercut_works_against_badly_worn_rival_with_a_real_pit_loss():
    """Fresh tyres vs a rival 25 laps into a stint, right behind them, 22s pit loss.

    The old version of this test used a 2s pit loss, "isolating the pace effect". That
    hid a bug: only our stop was charged, never the rival's, so with any real pit loss
    an undercut could essentially never work.
    """
    result = undercut_delta(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=25,
        gap_to_rival_s=0.5,
        pit_loss_s=22.0,
        laps_before_rival_stops=3,
    )
    assert result.works
    assert result.net_gain_s > 0
    assert result.rival_must_stay_out_laps == 0


def test_pit_loss_cancels_because_both_cars_stop():
    kwargs = {
        "our_fresh": fit(90.0, 0.05),
        "rival_current": fit(90.0, 0.10),
        "rival_tyre_age": 20,
        "gap_to_rival_s": 1.0,
        "laps_before_rival_stops": 2,
    }
    gains = {undercut_delta(pit_loss_s=p, **kwargs).net_gain_s for p in (2.0, 22.0, 30.0)}
    assert len({round(g, 9) for g in gains}) == 1


def test_undercut_gain_matches_a_hand_calculation():
    """Rival on 20-lap-old tyres stays out 2 laps; we start 1.0s behind.

    Rival: laps at age 20 and 21 = 92.0 + 92.1, then their out lap on fresh tyres = 90.0.
    Us: three laps on fresh tyres at age 0, 1, 2 = 90.0 + 90.05 + 90.1.
    Pit loss and out-lap penalty are paid by both and cancel.
    Gain = (92.0 + 92.1 + 90.0) - (90.0 + 90.05 + 90.1) - 1.0 = 2.95s.
    """
    result = undercut_delta(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=20,
        gap_to_rival_s=1.0,
        laps_before_rival_stops=2,
    )
    assert result.net_gain_s == pytest.approx(2.95)


def test_undercut_fails_against_fresh_tyres_and_a_big_gap():
    """Rival's tyres are barely older than ours: the undercut has nothing to work with."""
    result = undercut_delta(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=2,
        gap_to_rival_s=3.0,
        laps_before_rival_stops=2,
    )
    assert not result.works
    assert result.net_gain_s < 0


def test_reports_how_long_the_rival_must_stay_out():
    """Not enough after 1 lap, but the worn tyres cost more every lap they stay out."""
    kwargs = {
        "our_fresh": fit(90.0, 0.05),
        "rival_current": fit(90.0, 0.10),
        "rival_tyre_age": 10,
        "gap_to_rival_s": 2.5,
    }
    one_lap = undercut_delta(laps_before_rival_stops=1, **kwargs)
    assert not one_lap.works
    needed = one_lap.rival_must_stay_out_laps
    assert needed is not None and needed > 1
    assert undercut_delta(laps_before_rival_stops=needed, **kwargs).works
    assert not undercut_delta(laps_before_rival_stops=needed - 1, **kwargs).works


def test_undercut_that_can_never_work_says_so():
    """Rival on fresher, slower-degrading tyres: staying out longer never helps us."""
    result = undercut_delta(
        our_fresh=fit(91.0, 0.20),
        rival_current=fit(90.0, 0.05),
        rival_tyre_age=1,
        gap_to_rival_s=5.0,
    )
    assert not result.works
    assert result.rival_must_stay_out_laps is None


def test_undercut_needs_the_rival_to_stay_out_at_least_one_lap():
    with pytest.raises(ValueError, match="at least 1"):
        undercut_delta(
            our_fresh=fit(90.0, 0.05),
            rival_current=fit(90.0, 0.10),
            rival_tyre_age=10,
            gap_to_rival_s=1.0,
            laps_before_rival_stops=0,
        )


def test_bigger_gap_makes_the_undercut_harder():
    kwargs = {
        "our_fresh": fit(90.0, 0.05),
        "rival_current": fit(90.0, 0.10),
        "rival_tyre_age": 20,
        "pit_loss_s": 20.0,
        "laps_before_rival_stops": 2,
    }
    close = undercut_delta(gap_to_rival_s=1.0, **kwargs)
    far = undercut_delta(gap_to_rival_s=10.0, **kwargs)

    assert close.net_gain_s > far.net_gain_s


def test_optimal_stop_is_within_the_race():
    best_lap, total = optimal_stop_lap(
        current_fit=fit(90.0, 0.12),
        fresh_fit=fit(90.0, 0.05),
        current_lap=10,
        total_laps=50,
        current_tyre_age=10,
    )
    assert 10 <= best_lap < 50
    assert total > 0


def test_heavy_degradation_brings_the_stop_forward():
    common = {
        "fresh_fit": fit(90.0, 0.05),
        "current_lap": 10,
        "total_laps": 50,
        "current_tyre_age": 10,
    }

    mild_lap, _ = optimal_stop_lap(current_fit=fit(90.0, 0.06), **common)
    severe_lap, _ = optimal_stop_lap(current_fit=fit(90.0, 0.40), **common)

    assert severe_lap <= mild_lap


def test_optimal_stop_rejects_a_finished_race():
    with pytest.raises(ValueError, match="before total_laps"):
        optimal_stop_lap(
            current_fit=fit(90.0, 0.1),
            fresh_fit=fit(90.0, 0.05),
            current_lap=50,
            total_laps=50,
            current_tyre_age=10,
        )
