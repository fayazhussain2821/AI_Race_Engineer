"""Scoring the agent. No LLM, no race data."""

import asyncio
from pathlib import Path

import pytest

from ai_race_engineer import agent_eval as ev
from ai_race_engineer.usage import LLMCall

NUMBER = {"answer": {"type": "number", "tolerance": 0.0011}}
VERDICT = {"answer": {"type": "choice", "options": ["works", "fails", "too close to call"]}}
REFUSE = {"answer": {"type": "cannot_say"}}


@pytest.mark.parametrize(
    ("question", "expected", "text", "correct"),
    [
        (NUMBER, 0.1002, "ANSWER: 0.100 s/lap", True),
        (NUMBER, 0.1002, "**ANSWER: +0.1**", True),
        (NUMBER, 0.1002, "ANSWER: -0.100", False),
        (NUMBER, 0.1002, "ANSWER: 0.112", False),
        (NUMBER, 0.1002, "It wears 0.100 s/lap", False),  # no answer line
        (NUMBER, 0.1002, "ANSWER: cannot say", False),
        (VERDICT, "works", "ANSWER: works.", True),
        (VERDICT, "works", "ANSWER: fails", False),
        (VERDICT, "works", "ANSWER: works / fails / too close to call", False),
        (VERDICT, "works", "ANSWER: fails\nOn reflection:\nANSWER: works", True),
        (REFUSE, ev.CANNOT_SAY, "ANSWER: Cannot say", True),
        (REFUSE, ev.CANNOT_SAY, "ANSWER: 42", False),
    ],
)
def test_answers(question, expected, text, correct):
    assert ev.answer_is_correct(question, expected, ev.given_answer(text)) is correct


def test_right_tool_needs_the_right_inputs():
    question = {"tools_any": ["get_degradation", "compare_drivers"], "args": {"driver": "RUS"}}

    def used(name, args):
        return ev.used_right_tool(question, [{"name": name, "args": args}])

    assert used("get_degradation", {"driver": "RUS"})
    assert used("compare_drivers", {"drivers": ["VER", "RUS"]})
    assert not used("get_degradation", {"driver": "VER"})
    assert not used("get_session_info", {"driver": "RUS"})
    assert ev.used_right_tool(question, []) is False
    assert ev.used_right_tool({}, []) is None  # nothing required, so not scored


def test_untraced_numbers():
    sources = ["deg 0.1002, laps 24-51, base 67.09"]
    assert ev.untraced_numbers("1. HARD wears +0.10 over laps 24-51 from 67.1", sources) == []
    assert ev.untraced_numbers("in 2,890.98 seconds", ["time 2890.98"]) == []
    assert ev.untraced_numbers("Gains 3.7s, yes 3.7s, at 0.100", sources) == ["3.7"]


def test_radio_length():
    assert ev.radio_is_short("Box, box, undercut Norris.")
    assert ev.radio_is_short("Gap is 1.8 seconds, stay out.")  # a decimal is not a sentence
    assert not ev.radio_is_short("Box now. Norris is close.")
    assert not ev.radio_is_short("word " * 26)


UNDERCUT = {"category": "undercut", "truth": {"args": {"rival": "VER"}}}


@pytest.mark.parametrize(
    ("question", "expected", "radio", "problem"),
    [
        # real calls from the first run that a length check alone had passed
        ({"category": "look up"}, 25, "Box, box.", "instruction nobody asked for"),
        ({"category": "look up"}, 0.12, "Deg is twelve tenths a lap.", "number in words"),
        ({"category": "crossover"}, 45, "Crossover on lap 45.", "stint length given as a race lap"),
        (UNDERCUT, "works", "Box, box, take the undercut on Norris.", "wrong driver"),
        # other ways to be wrong
        (UNDERCUT, "fails", "Box, box, undercut Verstappen.", "wrong instruction"),
        (UNDERCUT, "works", "Stay out.", "wrong instruction"),
        ({"category": "pit window"}, 34, "Box, box.", "wrong instruction"),
        ({"category": "refuse"}, "cannot say", "Box now.", "wrong instruction"),
        ({"category": "read"}, 0.12, "Losing 0.21 seconds a lap.", "number not in the analysis"),
        # and right
        (UNDERCUT, "works", "Box, box, undercut Verstappen.", None),
        (UNDERCUT, "fails", "Stay out, the undercut on Verstappen fails.", None),
        ({"category": "pit window"}, 34, "Plan is to box on lap 34.", None),
        ({"category": "crossover"}, 45, "Hards come out ahead after 45 laps.", None),
        ({"category": "read"}, 2, "Hamilton made 2 pit stops.", None),
    ],
)
def test_radio_must_match_the_question_and_analysis(question, expected, radio, problem):
    analysis = "2 stops, 0.12 s/lap, lap 34, after 45 laps"
    found = ev.radio_problems(question, expected, analysis, radio)
    assert found == ([problem] if problem else [])


def _question(id):
    return {
        "id": id,
        "category": "read",
        "year": 2024,
        "circuit": "X",
        "drivers": [],
        "question": "Tyres?",
        "answer": {"type": "number", "tolerance": 0},
        "truth": {"value": 2},
    }


@pytest.fixture
def no_race_data(monkeypatch):
    monkeypatch.setattr("ai_race_engineer.data.session.cached_session", lambda *a: None)
    monkeypatch.setattr("ai_race_engineer.analysis.race_report", lambda *a: {})
    monkeypatch.setattr("ai_race_engineer.analysis.format_report", lambda *a: "")


def _run(n, limit, ask):
    questions = [_question(f"q{i}") for i in range(n)]
    return asyncio.run(ev.run(questions, limit, ask=ask, on_result=lambda _: None))


async def _good_reply(question, race_context, tools, answer_format):
    return {
        "analysis": "Two.\nANSWER: 2",
        "radio_call": "Two stops.",
        "tool_trace": [],
        "llm_calls": [LLMCall("radio", "claude-haiku-4-5", 0.1, 1, 1, 0.04, "end_turn")],
        "seconds": 1.0,
        "cost_usd": 0.04,
    }


def test_run_stops_at_the_cost_limit(no_race_data):
    report = _run(10, 0.10, _good_reply)
    assert report["asked"] == 3  # 0.12 spent: checked between questions
    assert "cost limit" in report["stopped_early"]
    assert report["summary"]["correct"] == {"passed": 3, "of": 3}
    assert "3 / 3" in ev.markdown(report)


def test_resume_skips_answered_questions_and_saves_each_answer(no_race_data):
    first = _run(2, 1.0, _good_reply)
    saved = []
    questions = [_question(f"q{i}") for i in range(4)]
    report = asyncio.run(
        ev.run(
            questions,
            1.0,
            ask=_good_reply,
            on_result=lambda _: None,
            done=first["results"],
            save=lambda r: saved.append(r["asked"]),
        )
    )
    assert [r["id"] for r in report["results"]] == ["q0", "q1", "q2", "q3"]
    assert saved == [3, 4]


def test_calls_are_paced_between_questions(no_race_data, monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(ev.asyncio, "sleep", sleep)
    questions = [_question(f"q{i}") for i in range(2)]
    asyncio.run(
        ev.run(questions, 1.0, ask=_good_reply, on_result=lambda _: None, calls_per_minute=5)
    )
    assert waits[0] == 0
    assert waits[1] == pytest.approx(11, abs=0.5)  # one call at 5 a minute, 1 s already used


def test_a_busy_provider_is_waited_for(no_race_data, monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(ev.asyncio, "sleep", sleep)
    attempts = []

    async def busy_twice(question, race_context, tools, answer_format):
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("503 UNAVAILABLE")
        return await _good_reply(question, race_context, tools, answer_format)

    report = _run(1, 1.0, busy_twice)
    assert report["asked"] == 1 and not report["errors"]
    assert waits == [0, 30, 60]


def test_a_daily_limit_is_not_waited_for():
    assert ev.is_temporary(RuntimeError("429 GenerateRequestsPerMinutePerProject"))
    assert ev.is_temporary(TimeoutError("ReadTimeout"))
    assert not ev.is_temporary(RuntimeError("429 GenerateRequestsPerDayPerProject"))
    assert not ev.is_temporary(RuntimeError("400 API_KEY_INVALID"))


def test_run_gives_up_after_repeated_errors(no_race_data):
    calls = []

    async def broken(question, race_context, tools, answer_format):
        calls.append(1)
        raise RuntimeError("no credits")

    report = _run(10, 1.0, broken)
    assert len(calls) == ev.MAX_ERRORS_IN_A_ROW
    assert report["errors"][0]["error"] == "RuntimeError: no credits"
    assert ev.markdown(report) == "no questions answered"


@pytest.mark.parametrize(
    ("name", "count"), [("agent_questions.json", 30), ("agent_questions_new.json", 20)]
)
def test_question_files_are_well_formed(name, count):
    questions = ev.load_questions(Path(__file__).parents[1] / "evals" / name)
    assert len({q["id"] for q in questions}) == len(questions) == count
    for q in questions:
        value = q["truth"].get("value")
        if q["answer"]["type"] == "choice" and value is not None:
            assert value in q["answer"]["options"]
        rival = q["truth"].get("args", {}).get("rival")
        if q["category"] == "undercut":
            assert rival in ev.DRIVER_NAMES
