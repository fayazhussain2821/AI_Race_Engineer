import pytest

from ai_race_engineer.models.fuel import fuel_corrected_lap_time, fuel_correction_delta


def test_heavy_car_corrects_to_a_faster_underlying_pace():
    """100 kg of fuel at 0.03 s/kg is 3 s of lap time that isn't the driver's fault."""
    assert fuel_corrected_lap_time(93.0, fuel_remaining_kg=100.0) == pytest.approx(90.0)


def test_empty_tank_is_a_no_op():
    assert fuel_corrected_lap_time(90.0, fuel_remaining_kg=0.0) == pytest.approx(90.0)


def test_correction_is_monotonic_in_fuel_load():
    heavy = fuel_corrected_lap_time(93.0, 100.0)
    light = fuel_corrected_lap_time(93.0, 10.0)
    assert heavy < light


def test_negative_fuel_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        fuel_corrected_lap_time(90.0, -1.0)


def test_delta_between_drivers_ten_laps_apart():
    # 10 laps x 1.8 kg/lap x 0.03 s/kg = 0.54 s of pure fuel advantage
    assert fuel_correction_delta(10, 1.8) == pytest.approx(0.54)


def test_zero_laps_apart_is_zero_delta():
    assert fuel_correction_delta(0, 1.8) == 0.0
