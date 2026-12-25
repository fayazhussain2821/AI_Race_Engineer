"""Score the LLM agent: right tool, right answer, no invented numbers, time and cost.

The correct answers come from this project's own data and strategy tools, called directly
without an LLM. So this measures whether the agent **uses and reports** the engine correctly.
Whether the engine itself is right is a separate question, answered by ``evaluation.py``.

Every question asks for a final ``ANSWER:`` line, which makes scoring exact but is a small
difference from how a user would ask. "cannot say" is offered on every question, so refusing
is always possible and never hinted at.
"""

import asyncio
import json
import re
import time
from pathlib import Path

DEFAULT_QUESTIONS = "evals/agent_questions.json"
CANNOT_SAY = "cannot say"
MAX_RADIO_WORDS = 25
DRIVER_NAMES = {
    "HAM": "hamilton",
    "HUL": "hulkenberg",
    "LEC": "leclerc",
    "NOR": "norris",
    "PER": "perez",
    "PIA": "piastri",
    "RUS": "russell",
    "SAI": "sainz",
    "TSU": "tsunoda",
    "VER": "verstappen",
}
MAX_ERRORS_IN_A_ROW = 2
BUSY_WAITS_S = (30, 60, 120)  # when the provider is overloaded or limits calls per minute

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_BOX_NOW = re.compile(r"\bbox,? box\b|\bbox now\b|\bpit now\b", re.IGNORECASE)
_BOX = re.compile(r"\b(?:box|pit(?! stops?)|pitting|undercut)\b", re.IGNORECASE)
_STAY_OUT = re.compile(r"\bstay(?:ing)? out\b", re.IGNORECASE)
_PUSH = re.compile(r"\bpush\b", re.IGNORECASE)
_NUMBER_WORD = re.compile(
    r"\b(?:point|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|tenths?|hundredths?)\b",
    re.IGNORECASE,
)
_ANSWER = re.compile(r"ANSWER:\s*(.+)", re.IGNORECASE)


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[dict]:
    return json.loads(Path(path).read_text())


def answer_format(question: dict) -> str:
    """The instruction for the final ``ANSWER:`` line."""
    answer = question["answer"]
    if "options" in answer:
        form = " / ".join(answer["options"])
    else:
        form = "<number>"
    return (
        f'End with one line: "ANSWER: {form}", or "ANSWER: {CANNOT_SAY}" '
        "if the data does not support an answer."
    )


# --- correct answers -----------------------------------------------------------------------


def expected_answer(question: dict):
    """The correct answer, from a stored value or by calling the tool named in ``truth``."""
    truth = question["truth"]
    if "tool" not in truth:
        value = truth["value"]
    else:
        from ai_race_engineer.mcp_servers import f1_data, strategy

        tool = getattr(f1_data, truth["tool"], None) or getattr(strategy, truth["tool"])
        value = tool(question["year"], question["circuit"], **truth["args"])
        for key in truth["field"].split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
    if value is None:
        raise ValueError(f"{question['id']}: the tool has no answer, so it cannot be scored")
    return CANNOT_SAY if question["answer"]["type"] == "cannot_say" else value


# --- scoring one reply ---------------------------------------------------------------------


def given_answer(analysis: str) -> str | None:
    """The text after the last ``ANSWER:``, or None if the agent left it out."""
    found = _ANSWER.findall(analysis)
    return found[-1].strip(" *_`\".'").lower() if found else None


def answer_is_correct(question: dict, expected, given: str | None) -> bool:
    if given is None:
        return False
    if expected == CANNOT_SAY or given.startswith(CANNOT_SAY):
        return expected == CANNOT_SAY and given.startswith(CANNOT_SAY)
    if question["answer"]["type"] == "choice":
        return given == str(expected).lower()
    number = re.search(r"[-+−]?\d+(?:\.\d+)?", given)
    if number is None:
        return False
    value = float(number.group().replace("−", "-"))
    return abs(value - float(expected)) <= question["answer"]["tolerance"] + 1e-9


def _same(given, wanted) -> bool:
    if isinstance(wanted, str):
        if isinstance(given, list):  # compare_drivers takes a list
            return wanted.lower() in [str(g).lower() for g in given]
        return str(given).lower() == wanted.lower()
    return given == wanted


def used_right_tool(question: dict, trace: list[dict]) -> bool | None:
    """Did one call use an accepted tool with the right inputs? None if no tool is required."""
    accepted = question.get("tools_any")
    if not accepted:
        return None
    wanted = question.get("args", {})
    for call in trace:
        args = dict(call["args"])
        args.setdefault("driver", args.get("drivers"))
        if call["name"] in accepted and all(_same(args.get(k), v) for k, v in wanted.items()):
            return True
    return False


def _plain(text: str) -> str:
    """2,890.98 -> 2890.98"""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def untraced_numbers(text: str, sources: list[str]) -> list[str]:
    """Numbers in ``text`` that appear in none of the sources, allowing for rounding.

    These are for a person to review, not proof of invention: an honest subtraction ("0.035
    s/lap apart") is also listed. Signs are ignored, because "laps 24-51" is not minus 51.
    """
    known = [float(n) for source in sources for n in _NUMBER.findall(_plain(source))]
    missing = []
    for shown in _NUMBER.findall(_plain(_LIST_MARKER.sub("", text))):
        decimals = len(shown.partition(".")[2])
        margin = 0.5 * 10**-decimals + 1e-9
        if not any(abs(k - float(shown)) <= margin for k in known) and shown not in missing:
            missing.append(shown)
    return missing


def radio_is_short(call: str) -> bool:
    """One sentence and no more than ``MAX_RADIO_WORDS`` words."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", call.strip()) if s]
    return len(sentences) == 1 and len(call.split()) <= MAX_RADIO_WORDS


def radio_problems(question: dict, expected, analysis: str, radio: str) -> list[str]:
    """Ways the radio call says something its question and analysis do not support.

    Rules, not a judge: they catch a wrong instruction, number or target driver. A wrong
    reason in plain words ("he's covering us") still needs a person to read it.
    """
    problems = []
    category = question["category"]
    box_now = bool(_BOX_NOW.search(radio))
    stay_out = bool(_STAY_OUT.search(radio))

    if untraced_numbers(radio, [analysis, question.get("question", "")]):
        problems.append("number not in the analysis")
    if _NUMBER_WORD.search(radio):
        problems.append("number in words")

    if category in ("read", "look up", "crossover"):  # facts: nothing to instruct
        if box_now or stay_out or _BOX.search(radio) or _PUSH.search(radio):
            problems.append("instruction nobody asked for")
        if category == "crossover" and re.search(rf"\blap {expected}\b", radio, re.IGNORECASE):
            problems.append("stint length given as a race lap")
    elif category == "undercut":
        if expected == "works" and (stay_out or not _BOX.search(radio)):
            problems.append("wrong instruction")
        if expected != "works" and box_now:
            problems.append("wrong instruction")
        target = re.search(r"\bundercut (?:on )?(\w+)", radio, re.IGNORECASE)
        rival = DRIVER_NAMES[question["truth"]["args"]["rival"]]
        if target and target[1].lower() in DRIVER_NAMES.values() and target[1].lower() != rival:
            problems.append("wrong driver")
    elif category == "pit window":
        if box_now or stay_out or str(expected) not in _NUMBER.findall(radio):
            problems.append("wrong instruction")
    elif category == "refuse" and (box_now or _PUSH.search(radio)):
        problems.append("wrong instruction")
    return problems


def score(question: dict, expected, reply: dict, race_context: str) -> dict:
    from ai_race_engineer.nodes import STRATEGIST_SYSTEM_PROMPT

    sources = [
        STRATEGIST_SYSTEM_PROMPT,
        race_context,
        question["question"],
        *(t["result"] for t in reply["tool_trace"]),
    ]
    given = given_answer(reply["analysis"])
    return {
        "id": question["id"],
        "category": question["category"],
        "expected": expected,
        "given": given,
        "correct": answer_is_correct(question, expected, given),
        "right_tool": used_right_tool(question, reply["tool_trace"]),
        "untraced_numbers": untraced_numbers(
            f"{reply['analysis']}\n{reply['radio_call']}", sources
        ),
        "radio_short": radio_is_short(reply["radio_call"]),
        "radio_problems": radio_problems(
            question, expected, reply["analysis"], reply["radio_call"]
        ),
        "sent_back": reply.get("sent_back", False),
        "cut_off": any(c.stop_reason == "max_tokens" for c in reply["llm_calls"]),
        "seconds": reply["seconds"],
        "cost_usd": reply["cost_usd"],
        "analysis": reply["analysis"],
        "radio_call": reply["radio_call"],
        "tool_trace": reply["tool_trace"],
        "llm_calls": [c.as_dict() for c in reply["llm_calls"]],
    }


def is_temporary(exc: Exception) -> bool:
    """Worth waiting for: an overloaded server or a per-minute limit, not a daily limit."""
    text = f"{type(exc).__name__}: {exc}"
    if "PerDay" in text:
        return False
    signs = ("503", "504", "529", "overloaded", "429", "rate_limit", "Timeout", "timed out")
    return any(sign in text for sign in signs)


async def _ask_patiently(ask, on_result, *args, **kwargs) -> dict:
    """Ask again from the start after each wait, so waiting never counts as answer time."""
    for wait in BUSY_WAITS_S:
        try:
            return await ask(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — providers raise unrelated types
            if not is_temporary(exc):
                raise
            on_result(f"  provider is busy, trying again in {wait}s")
            await asyncio.sleep(wait)
    return await ask(*args, **kwargs)


# --- running and reporting -----------------------------------------------------------------


async def run(
    questions: list[dict],
    max_cost_usd: float,
    ask=None,
    on_result=print,
    done: list[dict] | None = None,
    calls_per_minute: float | None = None,
    save=None,
) -> dict:
    """Ask every question, stopping once ``max_cost_usd`` is spent.

    The limit is checked between questions, so the last one can go slightly over it.

    Args:
        done: Results from an earlier run. Those questions are not asked again.
        calls_per_minute: Average rate to stay under. The wait is between questions, so it
            never counts towards an answer's time.
        save: Called with the report after every answer, so a crash loses nothing.
    """
    from ai_race_engineer.analysis import format_report, race_report
    from ai_race_engineer.data.session import cached_session

    tools = None
    if ask is None:
        from ai_race_engineer.agent import ask, load_tools

        tools = await load_tools()

    results: list[dict] = list(done or [])
    answered = {r["id"] for r in results}
    errors: list[dict] = []
    spent = 0.0
    stopped = None
    errors_in_a_row = 0
    wait_until = 0.0

    def report() -> dict:
        return {
            "summary": summarise(results),
            "asked": len(results),
            "planned": len(questions),
            "stopped_early": stopped,
            "errors": errors,
            "results": results,
        }

    for question in questions:
        if question["id"] in answered:
            continue
        if spent >= max_cost_usd:
            stopped = f"cost limit of ${max_cost_usd:.2f} reached"
            break
        expected = expected_answer(question)
        session = cached_session(question["year"], question["circuit"])
        context = format_report(race_report(session, question["drivers"]))
        await asyncio.sleep(max(0.0, wait_until - time.monotonic()))
        try:
            reply = await _ask_patiently(
                ask,
                on_result,
                question["question"],
                race_context=context,
                tools=tools,
                answer_format=answer_format(question),
            )
        except Exception as exc:  # noqa: BLE001 — one failed question must not lose the rest
            errors.append({"id": question["id"], "error": f"{type(exc).__name__}: {exc}"})
            on_result(f"  {question['id']}: failed ({type(exc).__name__})")
            errors_in_a_row += 1
            if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                stopped = f"{errors_in_a_row} errors in a row"
                break
            continue
        errors_in_a_row = 0
        if calls_per_minute:
            pause = len(reply["llm_calls"]) * 60 / calls_per_minute - reply["seconds"]
            wait_until = time.monotonic() + pause
        result = score(question, expected, reply, context)
        results.append(result)
        if save:
            save(report())
        if result["cost_usd"] is None:
            stopped = "no price known for this model, so the cost limit cannot be kept"
            break
        spent += result["cost_usd"]
        on_result(
            f"  {result['id']}: {'correct' if result['correct'] else 'WRONG'}  "
            f"{result['seconds']:.1f}s  ${result['cost_usd']:.4f}"
        )
    return report()


def _count(results: list[dict], key: str) -> dict:
    scored = [r[key] for r in results if r[key] is not None]
    return {"passed": sum(scored), "of": len(scored)}


def summarise(results: list[dict]) -> dict:
    if not results:
        return {}
    seconds = sorted(r["seconds"] for r in results)
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    categories = dict.fromkeys(r["category"] for r in results)
    return {
        "correct": _count(results, "correct"),
        "correct_by_category": {
            c: _count([r for r in results if r["category"] == c], "correct") for c in categories
        },
        "right_tool": _count(results, "right_tool"),
        "every_number_traced": {
            "passed": sum(not r["untraced_numbers"] for r in results),
            "of": len(results),
        },
        "radio_short": _count(results, "radio_short"),
        "radio_faithful": {
            "passed": sum(not r["radio_problems"] for r in results),
            "of": len(results),
        },
        "cut_off": sum(r["cut_off"] for r in results),
        "median_seconds": seconds[len(seconds) // 2],
        "slowest_seconds": seconds[-1],
        "total_cost_usd": round(sum(costs), 4),
        "mean_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
    }


def markdown(report: dict) -> str:
    s = report["summary"]
    if not s:
        return "no questions answered"

    def row(name: str, count: dict) -> str:
        return f"| {name} | {count['passed']} / {count['of']} |"

    mean_cost = "unknown" if s["mean_cost_usd"] is None else f"${s['mean_cost_usd']:.4f}"
    lines = ["| check | result |", "|---|---|", row("correct answer", s["correct"])]
    lines += [row(f"- {c}", n) for c, n in s["correct_by_category"].items()]
    lines += [
        row("right tool and inputs", s["right_tool"]),
        row("every number traced to a source", s["every_number_traced"]),
        row("radio call is short", s["radio_short"]),
        row("radio call matches the analysis", s["radio_faithful"]),
        f"| median time | {s['median_seconds']:.1f} s |",
        f"| slowest | {s['slowest_seconds']:.1f} s |",
        f"| mean cost at paid prices | {mean_cost} |",
        f"| total cost at paid prices | ${s['total_cost_usd']:.4f} |",
    ]
    return "\n".join(lines)
