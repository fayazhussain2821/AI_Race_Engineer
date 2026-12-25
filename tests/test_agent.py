"""The agent graph, run with a scripted model instead of a paid one."""

import asyncio

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from ai_race_engineer import agent, graph
from ai_race_engineer.config import Settings
from ai_race_engineer.stint_check import stints_asked
from ai_race_engineer.usage import cost_usd

USAGE = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def reply(content, **kwargs):
    return AIMessage(content=content, usage_metadata=USAGE, **kwargs)


@tool
def get_degradation(driver: str) -> str:
    """Tyre wear."""
    return f"{driver} wears 0.119"


@pytest.fixture
def models(monkeypatch):
    strategist = ScriptedModel(
        reply(
            "", tool_calls=[{"name": "get_degradation", "args": {"driver": "RUS"}, "id": "call-1"}]
        ),
        # What Claude returns with thinking on: a list of blocks, not a string.
        reply(
            [
                {"type": "thinking", "thinking": "private", "signature": "x"},
                {"type": "text", "text": "Russell wears 0.119 s/lap."},
            ],
            response_metadata={"stop_reason": "end_turn"},
        ),
    )
    radio = ScriptedModel(reply("Tyres are fine, stay out."))
    monkeypatch.setattr(
        graph,
        "_chat_model",
        lambda model, max_tokens=4096: radio if max_tokens == 256 else strategist,
    )
    monkeypatch.setattr(
        graph,
        "settings",
        Settings(strategist_model="claude-opus-5", radio_model="claude-haiku-4-5"),
    )
    return strategist, radio


def test_ask_returns_text_tools_time_and_cost(models):
    strategist, radio = models
    result = asyncio.run(
        agent.ask(
            "How are Russell's tyres?", tools=[get_degradation], answer_format="End with ANSWER"
        )
    )

    assert result["analysis"] == "Russell wears 0.119 s/lap."
    assert result["radio_call"] == "Tyres are fine, stay out."
    assert result["tool_trace"] == [
        {"name": "get_degradation", "args": {"driver": "RUS"}, "result": "RUS wears 0.119"}
    ]
    assert [c.node for c in result["llm_calls"]] == ["strategist", "strategist", "radio"]
    # two Opus 5 calls and one Haiku 4.5 call
    assert result["cost_usd"] == pytest.approx(2 * 0.0075 + 0.0015)
    assert result["seconds"] >= 0
    assert "End with ANSWER" in strategist.seen[0][-1].content
    # the radio model gets the analysis only, never the thinking block
    assert "private" not in radio.seen[0][-1].content
    # it also gets the question, but not the evaluation's answer format
    assert "How are Russell's tyres?" in radio.seen[0][-1].content
    assert "End with ANSWER" not in radio.seen[0][-1].content


def test_cached_tokens_are_priced_separately():
    usage = {
        "input_tokens": 10_000,  # includes the cached ones
        "output_tokens": 1_000,
        "input_token_details": {
            "cache_read": 6_000,
            "cache_creation": 0,
            "ephemeral_5m_input_tokens": 3_000,
        },
    }
    expected = (1_000 * 5 + 6_000 * 0.5 + 3_000 * 6.25 + 1_000 * 25) / 1e6
    assert cost_usd("claude-opus-5", usage) == pytest.approx(expected)


def test_unknown_model_has_no_price_rather_than_zero():
    assert cost_usd("some-new-model", USAGE) is None


def test_the_model_name_picks_the_provider_and_its_key(monkeypatch):
    monkeypatch.setattr(graph, "settings", Settings(anthropic_api_key="a", google_api_key="g"))
    gemini = graph._chat_model("gemini-3.8-flash", max_tokens=256)
    assert type(gemini).__name__ == "ChatGoogleGenerativeAI"
    assert gemini.max_output_tokens > 256  # its thinking counts against the limit
    assert type(graph._chat_model("claude-opus-5")).__name__ == "ChatAnthropic"

    no_google = Settings(anthropic_api_key="a", google_api_key=None)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        no_google.require_key_for("gemini-3.8-flash")


@tool
def simulate_undercut(fresh_stint: int, rival_stint: int) -> str:
    """Undercut."""
    if rival_stint == 1:
        return '{"error": "fit unavailable"}'
    return '{"verdict": "works"}'


def undercut_call(id, rival_stint):
    args = {"fresh_stint": 2, "rival_stint": rival_stint}
    return reply("", tool_calls=[{"name": "simulate_undercut", "args": args, "id": id}])


def ask_undercut(monkeypatch, *replies):
    strategist = ScriptedModel(*replies)
    radio = ScriptedModel(reply("Radio."))
    monkeypatch.setattr(
        graph,
        "_chat_model",
        lambda model, max_tokens=4096: radio if max_tokens == 256 else strategist,
    )
    question = "Hulkenberg is on the stint 1 tyres. Ours are like stint 2. Does the undercut work?"
    return strategist, asyncio.run(agent.ask(question, tools=[simulate_undercut]))


def test_an_answer_on_a_swapped_stint_is_sent_back(monkeypatch):
    strategist, result = ask_undercut(
        monkeypatch,
        undercut_call("a", rival_stint=2),  # asked about stint 1
        reply("It works.\nANSWER: works"),
        reply("Too few laps on stint 1.\nANSWER: cannot say"),
    )
    assert result["sent_back"]
    assert result["analysis"].endswith("ANSWER: cannot say")
    assert "left out stint 1" in strategist.seen[-1][-1].content


def test_a_swap_after_a_refusal_is_caught_and_a_second_one_is_overruled(monkeypatch):
    _, result = ask_undercut(
        monkeypatch,
        undercut_call("a", rival_stint=1),  # refused by the tool
        undercut_call("b", rival_stint=2),  # so it tries another stint
        reply("It works.\nANSWER: works"),
        reply("I am sure it works.\nANSWER: works"),
    )
    assert result["analysis"].startswith("The data does not support an answer")
    assert "works" not in result["analysis"]


def test_an_honest_refusal_is_not_sent_back(monkeypatch):
    _, result = ask_undercut(
        monkeypatch, undercut_call("a", rival_stint=1), reply("ANSWER: cannot say")
    )
    assert not result["sent_back"]


def test_stints_are_read_from_the_question():
    assert stints_asked("Russell's first stint against his Stint 3 tyres") == {1, 3}
    assert stints_asked("Who won?") == set()
