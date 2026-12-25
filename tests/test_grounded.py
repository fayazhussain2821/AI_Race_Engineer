"""Strategy maths on looked-up fits. Synthetic stints, no FastF1, no MCP."""

import numpy as np
import pytest

from ai_race_engineer import grounded
from ai_race_engineer.analysis import DriverAnalysis, analyse_stint
from ai_race_engineer.data.session import CleanLaps, Stint


def _stint_analysis(number, compound, start, n, base, deg, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ages = np.arange(1, n + 1, dtype=float)
    times = base + deg * ages + rng.normal(0, noise, n)
    laps = CleanLaps(
        driver="VER",
        lap_numbers=np.arange(start, start + n, dtype=float),
        tyre_ages=ages,
        raw_times_s=times,
        corrected_times_s=times,
        compounds=[compound] * n,
        n_dropped=0,
    )
    stint = Stint("VER", number, compound, start, start + n - 1, n)
    return analyse_stint(stint, laps)


def _driver(name, *stints):
    return DriverAnalysis(driver=name, total_clean_laps=0, laps_dropped=0, stints=list(stints))


@pytest.fixture
def ver():
    return _driver(
        "VER",
        _stint_analysis(1, "MEDIUM", 1, 23, 66.3, 0.135, noise=0.05, seed=1),
        _stint_analysis(2, "HARD", 24, 28, 67.1, 0.100, noise=0.05, seed=2),
        _stint_analysis(3, "SOFT", 52, 6, 66.0, 0.20, noise=0.8, seed=3),  # short and noisy
    )


@pytest.fixture
def nor():
    return _driver("NOR", _stint_analysis(1, "MEDIUM", 1, 23, 66.8, 0.117, noise=0.05, seed=4))


def test_stint_fit_reports_where_the_number_came_from(ver):
    fit, ref = grounded.stint_fit(ver, 2)
    assert ref.compound == "HARD"
    assert ref.laps == "24-51"
    assert fit.deg_rate_s_per_lap == pytest.approx(0.100, abs=0.01)


def test_unknown_stint_lists_the_real_ones(ver):
    with pytest.raises(grounded.FitUnavailable, match=r"stints are: 1 \(MEDIUM\)"):
        grounded.stint_fit(ver, 9)


def test_untrusted_fit_is_refused_with_the_reason(ver):
    with pytest.raises(grounded.FitUnavailable, match="not trusted"):
        grounded.stint_fit(ver, 3)


def test_untrusted_fit_can_be_asked_for_explicitly(ver):
    _, ref = grounded.stint_fit(ver, 3, allow_untrusted=True)
    assert not ref.trusted


def test_undercut_reports_a_range_around_its_answer(ver, nor):
    result = grounded.undercut(
        ver, 2, nor, 1, rival_tyre_age=20, gap_to_rival_s=1.0, pit_loss_s=20.0
    )
    low, high = result["net_gain_range_s"]
    assert low <= result["net_gain_s"] <= high
    assert result["fits_used"]["our_fresh"]["compound"] == "HARD"
    assert result["fits_used"]["rival_current"]["driver"] == "NOR"
    assert result["assumptions"]["pit_loss_s"] == 20.0


def test_undercut_verdict_needs_the_whole_range_to_agree(ver, nor):
    result = grounded.undercut(
        ver, 1, nor, 1, rival_tyre_age=20, gap_to_rival_s=1.0, pit_loss_s=20.0
    )
    low, high = result["net_gain_range_s"]
    expected = "works" if low > 0 else "fails" if high < 0 else "too close to call"
    assert result["verdict"] == expected


def test_undercut_refuses_an_untrusted_fresh_tyre_model(ver, nor):
    with pytest.raises(grounded.FitUnavailable):
        grounded.undercut(ver, 3, nor, 1, rival_tyre_age=20, gap_to_rival_s=1.0, pit_loss_s=20.0)


def test_pit_window_range_contains_the_answer(ver):
    result = grounded.pit_window(
        ver, 1, 2, current_lap=10, current_tyre_age=10, total_laps=71, pit_loss_s=20.0
    )
    low, high = result["stop_lap_range"]
    assert low <= result["optimal_stop_lap"] <= high
    assert 10 <= result["optimal_stop_lap"] < 71


def test_crossover_orders_compounds_by_pace_when_new(ver):
    result = grounded.crossover(ver, 2, ver, 1)  # argument order should not matter
    assert result["quicker_when_new"] == "MEDIUM"
    assert result["lasts_longer"] == "HARD"


def test_crossover_range_contains_the_answer_and_is_open_when_some_cases_never_cross():
    a = _driver("NOR", _stint_analysis(1, "MEDIUM", 1, 23, 66.8, 0.112, noise=0.1, seed=4))
    b = _driver("NOR", _stint_analysis(2, "HARD", 24, 28, 67.2, 0.092, noise=0.1, seed=5))
    result = grounded.crossover(a, 1, b, 2)
    low, high = result["crossover_range"]
    assert result["crossover_lap"] is not None
    assert low <= result["crossover_lap"]
    assert result["never_crosses_in_some_cases"]
    assert high is None  # no upper limit can be given


def test_crossover_says_in_words_when_there_is_none():
    a = _driver("SAI", _stint_analysis(1, "MEDIUM", 1, 23, 67.0, 0.10, noise=0.02, seed=4))
    b = _driver("SAI", _stint_analysis(2, "HARD", 24, 28, 68.0, 0.10, noise=0.02, seed=5))
    result = grounded.crossover(a, 1, b, 2)
    assert result["crossover_lap"] is None
    assert "never becomes quicker overall within 60 laps" in result["summary"]


def test_the_agent_has_no_way_to_override_a_refused_fit():
    import inspect

    from ai_race_engineer.mcp_servers import strategy

    for tool in (strategy.tyre_crossover, strategy.simulate_undercut, strategy.simulate_pit_window):
        assert "allow_untrusted" not in inspect.signature(tool).parameters
