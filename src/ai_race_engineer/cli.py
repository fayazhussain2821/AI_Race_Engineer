"""Command line entry point."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from functools import partial

from ai_race_engineer import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="race-engineer",
        description="AI race engineer: telemetry analysis and strategy calls.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    analyse = sub.add_parser(
        "analyse", help="Fit tyre degradation for a race (no LLM, no API key needed)"
    )
    analyse.add_argument("--year", type=int, required=True)
    analyse.add_argument("--circuit", required=True)
    analyse.add_argument("--drivers", nargs="+", required=True, help="e.g. VER NOR LEC")
    analyse.add_argument("--session", default="R")
    analyse.add_argument(
        "--source",
        choices=["fastf1", "openf1"],
        help="race data: fastf1 (F1TV login for uncached races) or openf1 (free). "
        "Default: RACE_DATA_SOURCE, else fastf1",
    )
    analyse.add_argument(
        "--fit-fuel",
        action="store_true",
        help="Estimate the fuel effect from this race instead of the global constant "
        "(experimental — see models/fuel_effect.py)",
    )

    strat = sub.add_parser(
        "strategy", help="Strategy findings from fitted data (no LLM, no API key needed)"
    )
    strat.add_argument("--year", type=int, required=True)
    strat.add_argument("--circuit", required=True)
    strat.add_argument("--drivers", nargs="+", required=True)
    strat.add_argument("--session", default="R")
    strat.add_argument(
        "--source",
        choices=["fastf1", "openf1"],
        help="race data: fastf1 (F1TV login for uncached races) or openf1 (free). "
        "Default: RACE_DATA_SOURCE, else fastf1",
    )

    plot = sub.add_parser("plot", help="Save a degradation chart as PNG (no API key needed)")
    plot.add_argument("--year", type=int, required=True)
    plot.add_argument("--circuit", required=True)
    plot.add_argument("--driver", required=True)
    plot.add_argument("--session", default="R")
    plot.add_argument(
        "--source",
        choices=["fastf1", "openf1"],
        help="race data: fastf1 (F1TV login for uncached races) or openf1 (free). "
        "Default: RACE_DATA_SOURCE, else fastf1",
    )
    plot.add_argument(
        "--out", default=None, help="Output path (default: ./plots/<race>_<driver>.png)"
    )

    ask_p = sub.add_parser("ask", help="Put a question to the race engineer (needs an API key)")
    ask_p.add_argument("question")
    ask_p.add_argument("--year", type=int, required=True)
    ask_p.add_argument("--circuit", required=True)
    ask_p.add_argument("--drivers", nargs="+", required=True)
    ask_p.add_argument("--session", default="R")

    ev = sub.add_parser(
        "evaluate",
        help="Replay races and score stop-lap calls against the teams' real stops (no LLM)",
    )
    ev.add_argument("--year", type=int, required=True)
    ev.add_argument("--circuits", nargs="+", required=True, help="e.g. Austria Hungary Monza")
    ev.add_argument("--drivers", nargs="*", help="default: every driver in each race")
    ev.add_argument("--session", default="R")
    ev.add_argument(
        "--source",
        choices=["fastf1", "openf1"],
        help="race data: fastf1 (F1TV login for uncached races) or openf1 (free). "
        "Default: RACE_DATA_SOURCE, else fastf1",
    )
    ev.add_argument(
        "--decision-after",
        type=int,
        default=10,
        help="ask the engine this many laps into each stint (default 10)",
    )
    ev.add_argument("--tolerance", type=int, default=2, help="a hit is within ± this many laps")
    ev.add_argument(
        "--fresh-model",
        choices=["field", "next-stint"],
        default="field",
        help="field: built from laps the field has run so far (real time, default); "
        "next-stint: the driver's actual next stint (upper bound, uses future data)",
    )
    ev.add_argument("--out", default="results/stop_lap_eval.json", help="JSON report path")

    ag = sub.add_parser(
        "evaluate-agent", help="Score the LLM agent on a fixed question set (needs an API key)"
    )
    ag.add_argument("--questions", default="evals/agent_questions.json")
    ag.add_argument("--ids", nargs="*", help="only these questions")
    ag.add_argument("--limit", type=int, help="only the first N questions")
    ag.add_argument(
        "--check",
        action="store_true",
        help="print the questions and correct answers without calling the LLM (free)",
    )
    ag.add_argument(
        "--max-cost", type=float, default=0.50, help="stop after spending this many USD"
    )
    ag.add_argument(
        "--per-minute",
        type=float,
        help="average LLM calls per minute to stay under (default: 5 for Gemini's free tier)",
    )
    ag.add_argument(
        "--resume", action="store_true", help="keep the answers in --out and ask only the rest"
    )
    ag.add_argument("--out", default="results/agent_eval.json", help="JSON report path")

    sub.add_parser("serve-strategy", help="Run the strategy MCP server over stdio")
    sub.add_parser("serve-data", help="Run the F1 data MCP server over stdio")

    return parser


def _explain_api_error(exc: Exception) -> str:
    """Turn a provider error into something actionable.

    A 40-line traceback is a poor way to learn that an account needs topping up.
    """
    text = str(exc)

    if "RESOURCE_EXHAUSTED" in text:
        return (
            "error: Gemini's free limit is used up for now.\n\n"
            "  Wait a minute and retry. If it still fails, the daily limit is reached; it resets "
            "at midnight Pacific time.\n"
            "  Your limits: https://aistudio.google.com/rate-limit"
        )
    if "API_KEY_INVALID" in text or "API key not valid" in text:
        return "error: the Gemini key was rejected.\n\n  Check GOOGLE_API_KEY in .env."
    if "credit balance is too low" in text or "insufficient_quota" in text:
        return (
            "error: the API account has no credits.\n\n"
            "  Add credits at https://platform.claude.com/settings/billing\n\n"
            "  The analysis layer needs no credits at all — try:\n"
            "    race-engineer analyse --year 2024 --circuit Austria --drivers VER NOR"
        )
    if "authentication_error" in text or "invalid x-api-key" in text:
        return (
            "error: the API key was rejected.\n\n"
            "  Check ANTHROPIC_API_KEY in .env — it should start with 'sk-ant-' "
            "and have no quotes or trailing spaces."
        )
    if "rate_limit" in text:
        return "error: rate limited by the API. Wait a moment and retry."
    if "not_found_error" in text or "model:" in text:
        return (
            f"error: the model was rejected — {text}\n\n"
            "  Check STRATEGIST_MODEL and RADIO_MODEL in .env."
        )
    return f"error: {type(exc).__name__}: {text}"


def _report(year: int, circuit: str, drivers: list[str], session_type: str) -> tuple[dict, str]:
    from ai_race_engineer.analysis import format_report, race_report
    from ai_race_engineer.data.session import load_session

    session = load_session(year, circuit, session_type)
    report = race_report(session, drivers)
    return report, format_report(report)


def _evaluate(args) -> int:
    import json
    from pathlib import Path

    from ai_race_engineer import evaluation
    from ai_race_engineer.analysis import analyse_driver
    from ai_race_engineer.config import settings
    from ai_race_engineer.data.session import (
        clean_laps_for_driver,
        get_stints,
        load_session,
        race_distance_laps,
        session_summary,
    )
    from ai_race_engineer.strategy_report import pit_loss_for

    results = []
    failed_races: dict[str, str] = {}
    for circuit in args.circuits:
        # One race that will not load (timing service down, no data yet) must not sink a
        # multi-race run. It is skipped, said so, and listed in the report.
        try:
            session = load_session(args.year, circuit, args.session)
            summary = session_summary(session)
            if not summary["drivers"]:
                raise ValueError("no lap data")
        except Exception as exc:  # noqa: BLE001 — FastF1 raises several unrelated types
            failed_races[circuit] = f"{type(exc).__name__}: {exc}"
            print(f"  {args.year} {circuit}: could not load, skipped ({exc})", file=sys.stderr)
            continue
        race = f"{args.year} {summary['event_name']}"
        total_laps = race_distance_laps(session)
        pit_loss = pit_loss_for(summary["circuit"])

        # Every driver's clean laps first: the field model learns from all of them.
        field = {}
        for driver in summary["drivers"]:
            try:
                field[driver] = clean_laps_for_driver(session, driver)
            except ValueError as exc:  # no laps, or every lap filtered out
                print(f"  {race} {driver}: skipped ({exc})", file=sys.stderr)

        for driver in args.drivers or summary["drivers"]:
            if driver not in field:
                continue
            clean = field[driver]
            stints = get_stints(session, driver)
            analysis = analyse_driver(session, driver, clean=clean)
            fresh = (
                evaluation.field_fresh_model(field, driver) if args.fresh_model == "field" else None
            )
            results += evaluation.replay_driver(
                race, clean, stints, analysis, total_laps, pit_loss, args.decision_after, fresh
            )

    groups = [
        evaluation.summarise(results, args.tolerance, "all stops"),
        # The optimiser answers "one more stop, then the flag": the right question only at
        # a driver's final stop.
        evaluation.summarise(
            [r for r in results if r.is_final_stop], args.tolerance, "final stops"
        ),
        evaluation.summarise(
            [r for r in results if not r.is_final_stop], args.tolerance, "earlier stops"
        ),
    ]
    report = {
        "protocol": {
            "year": args.year,
            "circuits": args.circuits,
            "decision_after_laps": args.decision_after,
            "tolerance_laps": args.tolerance,
            "data_source": settings.data_source,
            "fresh_tyre_model": (
                "field: laps the field has run up to the decision lap (real time)"
                if args.fresh_model == "field"
                else "next-stint: driver's actual next stint (upper bound, uses future data)"
            ),
            "baseline": "stop halfway through the remaining race",
        },
        "races_not_loaded": failed_races,
        "summary": groups,
        "stops": [r.as_dict() for r in results],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    loaded = len(args.circuits) - len(failed_races)
    print(f"{loaded} of {len(args.circuits)} races loaded")
    print(evaluation.markdown(groups, args.tolerance))
    skipped = groups[0].get("skipped", {})
    if skipped:
        print("\nskipped: " + ", ".join(f"{reason} ({n})" for reason, n in skipped.items()))
    if args.fresh_model == "next-stint":
        print(
            "\nFresh-tyre pace comes from each driver's actual next stint, which a real pit "
            "wall would not have: treat these as an upper bound."
        )
    else:
        print("\nFresh-tyre pace built only from laps the field had run by the decision lap.")
    print(f"full report: {out}")
    return 0


def _evaluate_agent(args) -> int:
    import json
    import logging
    from pathlib import Path

    from ai_race_engineer import agent_eval
    from ai_race_engineer.config import is_gemini, settings

    logging.disable(logging.WARNING)  # data loading and HTTP chatter would bury the results
    questions = agent_eval.load_questions(args.questions)
    if args.ids:
        unknown = set(args.ids) - {q["id"] for q in questions}
        if unknown:
            print(f"error: no such question: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 1
        questions = [q for q in questions if q["id"] in args.ids]
    questions = questions[: args.limit]

    if args.check:
        for q in questions:
            print(f"{q['id']} [{q['category']}, {q['circuit']}] {q['question']}")
            print(f"  -> {agent_eval.expected_answer(q)}")
        print(f"\n{len(questions)} questions, no LLM used")
        return 0

    try:
        settings.require_key_for(settings.strategist_model)
        settings.require_key_for(settings.radio_model)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    models = {"strategist": settings.strategist_model, "radio": settings.radio_model}
    out = Path(args.out)
    done = []
    if args.resume and out.exists():
        earlier = json.loads(out.read_text())
        if earlier["models"] != models:
            print(f"error: {out} was made with {earlier['models']}", file=sys.stderr)
            return 1
        done = earlier["results"]

    def save(report: dict) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"models": models, **report}, indent=2, ensure_ascii=False))

    per_minute = args.per_minute or (5 if any(map(is_gemini, models.values())) else None)
    print(f"strategist {models['strategist']}, radio {models['radio']}")
    report = asyncio.run(
        agent_eval.run(
            questions,
            args.max_cost,
            on_result=partial(print, flush=True),
            done=done,
            calls_per_minute=per_minute,
            save=save,
        )
    )
    if report["results"]:
        save(report)
    print(agent_eval.markdown(report))
    if report["stopped_early"]:
        print(
            f"\nstopped early after {report['asked']} of {report['planned']}: "
            f"{report['stopped_early']}"
        )
    for error in report["errors"]:
        print(f"{error['id']}: {error['error']}", file=sys.stderr)
    if report["results"]:
        print(f"full report: {out}")
    return 1 if report["errors"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if getattr(args, "source", None):
        # One switch for every loader below, including the cached one the MCP tools use.
        from ai_race_engineer.config import settings

        object.__setattr__(settings, "data_source", args.source)

    if args.command == "serve-strategy":
        from ai_race_engineer.mcp_servers.strategy import main as serve

        serve()
        return 0

    if args.command == "serve-data":
        from ai_race_engineer.mcp_servers.f1_data import main as serve

        serve()
        return 0

    if args.command == "analyse":
        if getattr(args, "fit_fuel", False):
            from ai_race_engineer.analysis import analyse_driver, format_report
            from ai_race_engineer.data.session import (
                clean_laps_for_driver,
                load_session,
                session_summary,
            )

            session = load_session(args.year, args.circuit, args.session)
            drivers = {}
            for d in args.drivers:
                clean = clean_laps_for_driver(session, d, fit_fuel_effect=True)
                drivers[d] = analyse_driver(session, d, clean=clean).to_dict()
                print(f"{d}: fuel effect {clean.fuel_estimate.label}")
            print()
            print(format_report({"session": session_summary(session), "drivers": drivers}))
            return 0

        _, text = _report(args.year, args.circuit, args.drivers, args.session)
        print(text)
        return 0

    if args.command == "strategy":
        from ai_race_engineer.analysis import analyse_driver
        from ai_race_engineer.data.session import load_session
        from ai_race_engineer.strategy_report import build_report

        session = load_session(args.year, args.circuit, args.session)
        report, _ = _report(args.year, args.circuit, args.drivers, args.session)
        analyses = [analyse_driver(session, d) for d in args.drivers]
        print(build_report(report, analyses))
        return 0

    if args.command == "plot":
        from pathlib import Path

        from ai_race_engineer.analysis import analyse_driver
        from ai_race_engineer.data.session import clean_laps_for_driver, load_session
        from ai_race_engineer.plotting import plot_degradation

        session = load_session(args.year, args.circuit, args.session)
        clean = clean_laps_for_driver(session, args.driver)
        analysis = analyse_driver(session, args.driver)
        out = Path(args.out or f"plots/{args.year}_{args.circuit}_{args.driver}.png")
        title = (
            f"{args.driver} — {args.year} {args.circuit} GP, "
            "fuel-corrected pace with fitted degradation"
        )
        path = plot_degradation(clean, analysis, title, out)
        print(f"saved {path}")
        return 0

    if args.command == "evaluate":
        return _evaluate(args)

    if args.command == "evaluate-agent":
        return _evaluate_agent(args)

    if args.command == "ask":
        from ai_race_engineer.agent import ask

        _, context = _report(args.year, args.circuit, args.drivers, args.session)
        try:
            result = asyncio.run(ask(args.question, race_context=context))
        except RuntimeError as exc:  # missing API key
            print(f"error: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 — surface API failures readably
            print(_explain_api_error(exc), file=sys.stderr)
            return 1

        if result["tool_calls"]:
            print(f"[tools used: {', '.join(result['tool_calls'])}]\n")
        print(result["analysis"])
        print(f"\n📻 RADIO: {result['radio_call']}")
        cost = result["cost_usd"]
        print(
            f"\n[{result['seconds']:.1f} s, {len(result['llm_calls'])} LLM calls, "
            f"{'cost unknown' if cost is None else f'${cost:.4f}'}]"
        )
        return 0

    print("AI Race Engineer is on the pit wall. Try: race-engineer analyse --help")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
