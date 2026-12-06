from ai_race_engineer.fast_loop.rules import evaluate_rules


def make_state(**overrides):
    state = {
        "session": {
            "year": 2025,
            "circuit": "Austria",
            "session_type": "R",
            "total_laps": 70,
            "pit_loss_s": 20.0,
        },
        "lap": 30,
        "stint": {
            "compound": "MEDIUM",
            "tyre_age_laps": 12,
            "stint_start_lap": 18,
            "deg_rate_s_per_lap": 0.08,
            "fit_confidence": 0.9,
        },
        "fuel": {
            "remaining_kg": 60.0,
            "consumption_kg_per_lap": 1.5,
            "laps_of_fuel_remaining": 40.0,
        },
        "gaps": {},
        "weather": {
            "air_temp_c": 24.0,
            "track_temp_c": 41.0,
            "humidity_pct": 40.0,
            "rainfall": False,
        },
        "flags": [],
        "hypotheses": [],
        "messages": [],
    }
    state.update(overrides)
    return state


def test_quiet_state_produces_no_alerts():
    assert evaluate_rules(make_state()) == []


def test_fuel_shortfall_is_critical():
    state = make_state(
        fuel={
            "remaining_kg": 20.0,
            "consumption_kg_per_lap": 1.5,
            "laps_of_fuel_remaining": 13.0,
        }
    )
    alerts = evaluate_rules(state)
    codes = [a.code for a in alerts]
    assert "FUEL_SHORT" in codes
    assert any(a.severity == "critical" for a in alerts)


def test_rival_inside_drs_range_raises_a_threat():
    alerts = evaluate_rules(make_state(gaps={"NOR": 0.7}))
    assert [a.code for a in alerts] == ["DRS_THREAT"]
    assert "NOR" in alerts[0].message


def test_being_within_drs_of_the_car_ahead_is_an_opportunity():
    alerts = evaluate_rules(make_state(gaps={"PIA": -0.6}))
    assert [a.code for a in alerts] == ["DRS_CHANCE"]


def test_distant_rival_is_ignored():
    assert evaluate_rules(make_state(gaps={"VER": 8.0})) == []


def test_safety_car_raises_a_critical_alert():
    state = make_state(
        flags=[{"lap": 30, "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED"}]
    )
    alerts = evaluate_rules(state)
    assert any(a.code == "SAFETY_CAR" for a in alerts)


def test_safety_car_alert_does_not_make_the_strategy_call():
    """Whether to pit under a safety car is the strategist's decision, not a fixed rule."""
    state = make_state(
        flags=[{"lap": 30, "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED"}]
    )
    (alert,) = [a for a in evaluate_rules(state) if a.code == "SAFETY_CAR"]
    assert "box" not in alert.message.lower()


def test_alert_messages_are_radio_length():
    """The fast loop's output goes straight to the driver — it must stay terse."""
    state = make_state(gaps={"NOR": 0.5, "PIA": -0.8})
    for alert in evaluate_rules(state):
        assert len(alert.message) < 60, alert.message
