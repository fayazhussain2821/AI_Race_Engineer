"""Did the strategist calculate with the stints it was asked about?

Told in its prompt never to swap stints, the model still did it now and then: asked about a
stint with too few laps, it quietly used the next one and gave a confident answer. A prompt
cannot rule that out, so this compares the question with the tool calls.

It works on stint numbers only. If two drivers' stint numbers are mixed up but the same numbers
appear, it does not notice.
"""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

STINT_ARGS = ("stint_a", "stint_b", "fresh_stint", "current_stint", "rival_stint")
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_NUMBERED = re.compile(r"\bstint (\d+)\b", re.IGNORECASE)
_NAMED = re.compile(rf"\b({'|'.join(_ORDINALS)}) stint\b", re.IGNORECASE)


def stints_asked(question: str) -> set[int]:
    return {int(n) for n in _NUMBERED.findall(question)} | {
        _ORDINALS[word.lower()] for word in _NAMED.findall(question)
    }


def _failed(result: str) -> bool:
    try:
        return "error" in json.loads(result)
    except (ValueError, TypeError):
        return True  # not a strategy result, so nothing was calculated


def stints_used(messages: list) -> set[int]:
    """Stints in the strategy calls that returned a result. Refused calls do not count."""
    results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    return {
        int(call["args"][name])
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if not _failed(results.get(call["id"], ""))
        for name in STINT_ARGS
        if call["args"].get(name) is not None
    }


def missing_stints(question: str, messages: list) -> list[int]:
    """Stints asked about but left out of the calculation. Empty if nothing was calculated."""
    used = stints_used(messages)
    return sorted(stints_asked(question) - used) if used else []
