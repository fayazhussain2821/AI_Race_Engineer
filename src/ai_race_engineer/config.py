"""Runtime configuration, loaded from the environment."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Everything the app reads from the environment.

    Only ``anthropic_api_key`` is required, and only once the agent layer runs — the
    strategy engine and data layer work without any credentials at all.
    """

    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    strategist_model: str = field(
        default_factory=lambda: os.getenv("STRATEGIST_MODEL", "claude-opus-5")
    )
    radio_model: str = field(default_factory=lambda: os.getenv("RADIO_MODEL", "claude-haiku-4-5"))
    fastf1_cache_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FASTF1_CACHE_DIR", "./cache"))
    )
    openf1_api_key: str | None = field(default_factory=lambda: os.getenv("OPENF1_API_KEY"))
    # Where race data comes from: "fastf1" (needs an F1TV login for uncached races since
    # October 2026) or "openf1" (free, no login, 2023 onwards). See data/openf1.py.
    data_source: str = field(
        default_factory=lambda: os.getenv("RACE_DATA_SOURCE", "fastf1").strip().lower()
    )

    def require_anthropic_key(self) -> str:
        if not self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.anthropic_api_key


settings = Settings()
