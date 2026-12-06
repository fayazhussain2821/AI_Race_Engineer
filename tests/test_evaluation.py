"""Stop-lap replay. Synthetic races, no FastF1."""

import numpy as np
import pytest

from ai_race_engineer import evaluation
from ai_race_engineer.data.session import CleanLaps, Stint
from ai_race_engineer.models.tyre import DegradationFit


def _race(stint_bounds, deg=0.1, base=90.0, poison_after=None):
    """Clean laps for one driver. Laps after `poison_after` get absurd times."""
    laps, ages, times = [], [], []
    for start, end in stint_bounds:
        for lap in range(start, end + 1):
            age = lap - start + 1
            t = base + deg * age
            if poison_after is not None and lap > poison_after:
                t += 50.0
            laps.append(lap)
            ages.append(age)
            times.append(t)
    clean = CleanLaps(
        driver="VER",
        lap_numbers=np.array(laps, dtype=float),
        tyre_ages=np.array(ages, dtype=float),
        raw_times_s=np.array(times),
        corrected_times_s=np.array(times),
        compounds=["MEDIUM"] * len(laps),
        n_dropped=0,
    )
    stints = [
        Stint("VER", i + 1, "MEDIUM" if i == 0 else "HARD", s, e, e - s + 1)
        for i, (s, e) in enumerate(stint_bounds)
    ]
    return clean, stints


FRESH = DegradationFit(90.5, 0.05, 0.0, 1.0, 20)


def test_engine_never_sees_laps_after_the_decision_lap():
    """Laps after the decision lap are poisoned: if any leaked into the fit, the call moves."""
    clean, stints = _race([(1, 25), (26, 50)])
    poisoned, _ = _race([(1, 25), (26, 50)], poison_after=11)

    a = evaluation.replay_stop("test", clean, stints, 0, FRESH, 50, 20.0, decision_after=10)
    b = evaluation.replay_stop("test", poisoned, stints, 0, FRESH, 50, 20.0, decision_after=10)

    assert a.decision_lap == 11
    assert a.predicted_stop_lap == b.predicted_stop_lap


def test_stop_before_the_decision_lap_is_skipped_not_guessed():
    clean, stints = _race([(1, 8), (9, 50)])
    result = evaluation.replay_stop("test", clean, stints, 0, FRESH, 50, 20.0, decision_after=10)
    assert result.skipped == "stopped before the decision lap"
    assert result.predicted_stop_lap is None


def test_missing_next_compound_fit_is_skipped():
    clean, stints = _race([(1, 25), (26, 50)])
    result = evaluation.replay_stop("test", clean, stints, 0, None, 50, 20.0)
    assert result.skipped == "no trusted fit for the next compound"


def test_prediction_comes_with_a_range_and_a_baseline():
    clean, stints = _race([(1, 25), (26, 50)])
    result = evaluation.replay_stop("test", clean, stints, 0, FRESH, 50, 20.0)

    low, high = result.predicted_range
    assert low <= result.predicted_stop_lap <= high
    assert result.baseline_stop_lap == 11 + (50 - 11) // 2
    assert result.error_laps == result.predicted_stop_lap - 25


def _done(error, baseline_error):
    return evaluation.StopEval(
        race="r",
        driver="VER",
        stint_number=1,
        compound="MEDIUM",
        next_compound="HARD",
        driver_stints=2,
        actual_stop_lap=20,
        decision_lap=11,
        predicted_stop_lap=20 + error,
        baseline_stop_lap=20 + baseline_error,
    )


def test_summary_counts_hits_within_tolerance():
    results = [_done(0, 10), _done(2, 10), _done(-3, 1), _done(5, 2)]
    results.append(
        evaluation.StopEval("r", "NOR", 1, "SOFT", "HARD", 2, 6, skipped="stopped early")
    )
    s = evaluation.summarise(results, tolerance=2)

    assert s["stops"] == 5 and s["evaluated"] == 4
    assert s["skipped"] == {"stopped early": 1}
    assert s["engine"]["hit_rate"] == 0.5
    assert s["baseline"]["hit_rate"] == 0.5
    assert s["engine"]["mean_signed_error_laps"] == pytest.approx(1.0)
    low, high = s["engine"]["hit_rate_ci95"]
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_summary_of_nothing_evaluated_has_no_rates():
    s = evaluation.summarise([], tolerance=2)
    assert s["evaluated"] == 0 and "engine" not in s
    assert "0 / 0" in evaluation.markdown([s], 2)


def test_final_stop_is_marked():
    clean, stints = _race([(1, 20), (21, 40), (41, 60)])
    first = evaluation.replay_stop("t", clean, stints, 0, FRESH, 60, 20.0)
    last = evaluation.replay_stop("t", clean, stints, 1, FRESH, 60, 20.0)
    assert not first.is_final_stop
    assert last.is_final_stop
