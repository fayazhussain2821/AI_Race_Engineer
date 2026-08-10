"""MCP servers exposing the query surface to the agent.

Deliberately *not* the telemetry stream — MCP is request/response, and pushing ~3.7 Hz
telemetry through it would be both an abuse of the protocol and a latency disaster. The
fast loop reads telemetry directly.
"""
