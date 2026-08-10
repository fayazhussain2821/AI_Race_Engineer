"""The fast loop: deterministic alerts with a sub-100 ms budget. No LLM, ever."""

from ai_race_engineer.fast_loop.rules import Alert, evaluate_rules

__all__ = ["Alert", "evaluate_rules"]
