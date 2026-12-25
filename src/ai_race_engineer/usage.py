"""Time, tokens and cost of every LLM call."""

import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass

# USD per million tokens: input, output, 5-minute cache write, 1-hour cache write, cache read.
# From https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-24.
PRICES_PER_MTOK = {
    "claude-opus-5-6": (4.0, 20.0, 5.0, 8.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 5.0, 8.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 6.25, 10.0, 0.50),
    "claude-sonnet-5-6": (2.0, 10.0, 2.5, 4.0, 0.10),
    "claude-haiku-4-5": (1.0, 5.0, 1.25, 2.0, 0.10),
    # Gemini: the paid-tier price from 2027-01-01, from https://aistudio.google.com/docs/pricing.
    # The free tier bills nothing, so for it this is "what it would cost". Cached tokens are
    # priced as normal input, which can only overstate the cost.
    "gemini-3.8-flash": (1.5, 7.5, 1.5, 1.5, 1.5),
    "gemini-3.5-flash-lite": (0.3, 2.5, 0.3, 0.3, 0.3),
}


@dataclass(frozen=True)
class LLMCall:
    node: str
    model: str
    seconds: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model's price is not in the table
    stop_reason: str | None

    def as_dict(self) -> dict:
        return asdict(self)


def cost_usd(model: str, usage: dict) -> float | None:
    """Price one call. ``usage`` is LangChain's ``usage_metadata``.

    Its ``input_tokens`` already includes cached tokens, so those are taken out before the
    normal input price is applied.
    """
    prices = PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    price_in, price_out, price_write_5m, price_write_1h, price_read = prices
    details = usage.get("input_token_details") or {}
    read = details.get("cache_read") or 0
    write_1h = details.get("ephemeral_1h_input_tokens") or 0
    write_5m = (details.get("ephemeral_5m_input_tokens") or 0) + (
        details.get("cache_creation") or 0
    )
    plain = usage.get("input_tokens", 0) - read - write_5m - write_1h
    total = (
        plain * price_in
        + usage.get("output_tokens", 0) * price_out
        + write_5m * price_write_5m
        + write_1h * price_write_1h
        + read * price_read
    )
    return total / 1_000_000


def timed_call(llm, messages: list, node: str, model: str):
    """Call the model and return ``(response, LLMCall)``."""
    start = time.perf_counter()
    response = llm.invoke(messages)
    seconds = time.perf_counter() - start
    usage = response.usage_metadata or {}
    meta = response.response_metadata
    stop_reason = meta.get("stop_reason") or meta.get("finish_reason")  # Claude, Gemini
    return response, LLMCall(
        node=node,
        model=model,
        seconds=round(seconds, 3),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cost_usd=cost_usd(model, usage) if usage else None,
        stop_reason=stop_reason.lower() if stop_reason else None,
    )


def total_cost(calls: Iterable[LLMCall]) -> float | None:
    """Sum of the calls, or None if any price is unknown (a partial sum would mislead)."""
    costs = [c.cost_usd for c in calls]
    return None if any(c is None for c in costs) else sum(costs)
