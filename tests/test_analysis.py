"""Analysis-layer tests.

Synthetic data only — no network, so these run anywhere including a cold Kaggle kernel.
The FastF1 integration is covered by `race-engineer analyse` against a real session.
"""

import numpy as np

from ai_race_engineer.analysis import (
    MAX_TRUSTED_DEG_CI95_S_PER_LAP,
    analyse_stint,
    format_report,
)
from ai_race_engineer.data.session import CleanLaps, Stint


def make_clean_laps(n=20, base=90.0, deg=0.10, noise=0.0, seed=0, start_lap=1):
    rng = np.random.default_rng(seed)
    ages = np.arange(n, dtype=float)
    times = base + deg * ages + rng.normal(0, noise, n)
    return CleanLaps(
        driver="VER",
        lap_numbers=np.arange(start_lap, start_lap + n, dtype=float),
        tyre_ages=ages,
        raw_times_s=times,
        corrected_times_s=times,
        compounds=["MEDIUM"] * n,
        n_dropped=0,
    )


def make_stint(start_lap=1, end_lap=20, compound="MEDIUM"):
    return Stint(
        driver="VER",
        stint_number=1,
        compound=compound,
        start_lap=start_lap,
        end_lap=end_lap,
        n_laps=end_lap - start_lap + 1,
    )


def test_clean_stint_is_trusted_and_recovers_degradation():
    analysis = analyse_stint(make_stint(), make_clean_laps(deg=0.10))

    assert analysis.trusted
    assert analysis.deg_rate_s_per_lap == 0.1
    assert analysis.r_squared == 1.0
    assert analysis.note == ""


def test_short_stint_is_not_fitted():
    analysis = analyse_stint(make_stint(end_lap=3), make_clean_laps(n=3, start_lap=1))

    assert not analysis.trusted
    assert analysis.deg_rate_s_per_lap is None
    assert "too few" in analysis.note


def test_noisy_stint_is_flagged_untrusted():
    """A fit that's describing noise must not be presented as a finding."""
    analysis = analyse_stint(make_stint(), make_clean_laps(deg=0.001, noise=1.5, seed=3))

    assert analysis.deg_ci95_s_per_lap > MAX_TRUSTED_DEG_CI95_S_PER_LAP
    assert not analysis.trusted
    assert "weak fit" in analysis.note


def test_flat_but_precise_stint_is_trusted():
    """Monza's case: barely any degradation, measured precisely. That is a finding.

    Under the old R² rule this was rejected as noise — little variation to explain
    means a low R², however tightly the slope is pinned down.
    """
    analysis = analyse_stint(make_stint(), make_clean_laps(deg=0.002, noise=0.05, seed=1))

    assert analysis.r_squared < 0.5
    assert analysis.deg_ci95_s_per_lap < MAX_TRUSTED_DEG_CI95_S_PER_LAP
    assert analysis.trusted


def test_short_noisy_stint_is_untrusted_even_with_a_dramatic_slope():
    """The Austria end-of-race case: 5 laps, a big negative slope, a huge interval."""
    analysis = analyse_stint(
        make_stint(end_lap=5), make_clean_laps(n=5, deg=-0.5, noise=0.8, seed=2)
    )

    assert not analysis.trusted
    assert "weak fit" in analysis.note


def test_negative_but_uncertain_slope_is_not_called_negative():
    """Slightly negative with an interval spanning zero: flat, not 'tyres got faster'."""
    analysis = analyse_stint(make_stint(), make_clean_laps(deg=-0.001, noise=0.05, seed=4))

    assert analysis.trusted
    assert "negative" not in analysis.note


def test_negative_degradation_is_flagged():
    analysis = analyse_stint(make_stint(), make_clean_laps(deg=-0.05))

    assert not analysis.trusted
    assert "negative degradation" in analysis.note


def test_fit_roundtrips_into_a_degradation_fit():
    analysis = analyse_stint(make_stint(), make_clean_laps(base=90.0, deg=0.1))
    fit = analysis.fit

    assert fit is not None
    assert fit.predicted_lap_time(10) == 91.0


def test_unfitted_stint_has_no_fit_object():
    assert analyse_stint(make_stint(end_lap=3), make_clean_laps(n=3)).fit is None


def test_format_report_marks_untrusted_stints():
    report = {
        "session": {
            "year": 2024,
            "event_name": "Austrian Grand Prix",
            "session_type": "Race",
            "total_laps": 71,
        },
        "drivers": {
            "VER": {
                "driver": "VER",
                "total_clean_laps": 63,
                "laps_dropped": 8,
                "stints": [
                    {
                        "stint_number": 1,
                        "compound": "MEDIUM",
                        "start_lap": 1,
                        "end_lap": 23,
                        "n_laps": 23,
                        "n_clean_laps": 21,
                        "base_pace_s": 66.34,
                        "deg_rate_s_per_lap": 0.135,
                        "r_squared": 0.98,
                        "trusted": True,
                        "note": "",
                    },
                    {
                        "stint_number": 2,
                        "compound": "SOFT",
                        "start_lap": 65,
                        "end_lap": 71,
                        "n_laps": 7,
                        "n_clean_laps": 5,
                        "base_pace_s": 73.19,
                        "deg_rate_s_per_lap": -0.553,
                        "r_squared": 0.31,
                        "trusted": False,
                        "note": "weak fit (R²=0.31) — treat as indicative only",
                    },
                ],
            }
        },
    }

    text = format_report(report)

    assert "Austrian Grand Prix" in text
    assert "MEDIUM" in text and "SOFT" in text
    assert "⚠" in text  # the untrusted stint is visibly flagged
    assert "63 clean laps" in text


def test_subsetting_clean_laps_to_a_stint():
    clean = make_clean_laps(n=30, start_lap=1)
    subset = clean.for_stint(make_stint(start_lap=5, end_lap=14))

    assert len(subset) == 10
    assert subset.lap_numbers.min() == 5
    assert subset.lap_numbers.max() == 14
