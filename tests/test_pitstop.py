import pytest

from ai_race_engineer.models.pitstop import optimal_stop_lap, undercut_delta
from ai_race_engineer.models.tyre import DegradationFit


def fit(base: float, deg: float) -> DegradationFit:
    return DegradationFit(base, deg, 0.0, 1.0, 20)


def test_undercut_works_against_badly_worn_rival():
    """Fresh tyres vs a rival 25 laps into a stint, right behind them."""
    result = undercut_delta(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=25,
        gap_to_rival_s=0.5,
        pit_loss_s=2.0,  # unrealistically low, isolating the pace effect
        laps_before_rival_stops=3,
    )
    assert result.works
    assert result.net_gain_s > 0


def test_undercut_fails_with_a_large_pit_loss():
    result = undercut_delta(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=5,
        gap_to_rival_s=2.0,
        pit_loss_s=22.0,
        laps_before_rival_stops=2,
    )
    assert not result.works
    assert result.net_gain_s < 0
    assert result.laps_to_clear > 0


def test_bigger_gap_makes_the_undercut_harder():
    kwargs = dict(
        our_fresh=fit(90.0, 0.05),
        rival_current=fit(90.0, 0.10),
        rival_tyre_age=20,
        pit_loss_s=20.0,
        laps_before_rival_stops=2,
    )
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
    common = dict(fresh_fit=fit(90.0, 0.05), current_lap=10, total_laps=50, current_tyre_age=10)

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
