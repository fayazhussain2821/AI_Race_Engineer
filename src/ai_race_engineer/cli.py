"""Command line entry point."""

import argparse
from collections.abc import Sequence

from ai_race_engineer import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="race-engineer",
        description="AI race engineer: telemetry analysis and strategy calls.",
    )
    parser.add_argument("--version", action="version", version=__version__)

    sub = parser.add_subparsers(dest="command")

    strategy = sub.add_parser("strategy", help="Run the strategy engine on a stint (no LLM)")
    strategy.add_argument("--year", type=int, required=True)
    strategy.add_argument("--circuit", required=True)
    strategy.add_argument("--driver", required=True)

    sub.add_parser("serve-strategy", help="Run the strategy MCP server over stdio")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "serve-strategy":
        from ai_race_engineer.mcp_servers.strategy import main as serve

        serve()
        return 0

    if args.command == "strategy":
        print(f"Phase 1: load {args.year} {args.circuit} for {args.driver} via FastF1.")
        return 0

    print("AI Race Engineer is on the pit wall. See ROADMAP.md for what's next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
