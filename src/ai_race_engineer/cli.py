"""Command line entry point."""

import argparse
import asyncio
import sys
from collections.abc import Sequence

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

    ask_p = sub.add_parser("ask", help="Put a question to the race engineer (needs an API key)")
    ask_p.add_argument("question")
    ask_p.add_argument("--year", type=int, required=True)
    ask_p.add_argument("--circuit", required=True)
    ask_p.add_argument("--drivers", nargs="+", required=True)
    ask_p.add_argument("--session", default="R")

    sub.add_parser("serve-strategy", help="Run the strategy MCP server over stdio")
    sub.add_parser("serve-data", help="Run the F1 data MCP server over stdio")

    return parser


def _report(year: int, circuit: str, drivers: list[str], session_type: str) -> tuple[dict, str]:
    from ai_race_engineer.analysis import format_report, race_report
    from ai_race_engineer.data.session import load_session

    session = load_session(year, circuit, session_type)
    report = race_report(session, drivers)
    return report, format_report(report)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "serve-strategy":
        from ai_race_engineer.mcp_servers.strategy import main as serve

        serve()
        return 0

    if args.command == "serve-data":
        from ai_race_engineer.mcp_servers.f1_data import main as serve

        serve()
        return 0

    if args.command == "analyse":
        _, text = _report(args.year, args.circuit, args.drivers, args.session)
        print(text)
        return 0

    if args.command == "ask":
        from ai_race_engineer.agent import ask

        _, context = _report(args.year, args.circuit, args.drivers, args.session)
        try:
            result = asyncio.run(ask(args.question, race_context=context))
        except RuntimeError as exc:  # missing API key
            print(f"error: {exc}", file=sys.stderr)
            return 1

        if result["tool_calls"]:
            print(f"[tools used: {', '.join(result['tool_calls'])}]\n")
        print(result["analysis"])
        print(f"\n📻 RADIO: {result['radio_call']}")
        return 0

    print("AI Race Engineer is on the pit wall. Try: race-engineer analyse --help")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
