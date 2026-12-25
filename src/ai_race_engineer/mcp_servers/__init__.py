"""MCP servers exposing the query surface to the agent.

Deliberately *not* the telemetry stream — MCP is request/response, and pushing ~3.7 Hz
telemetry through it would be both an abuse of the protocol and a latency disaster. The
fast loop reads telemetry directly.
"""

import warnings

# Raised inside the mcp package when a server is created. Harmless, and nothing here uses it.
warnings.filterwarnings("ignore", message="Field 'lifespan' has an incomplete definition")
