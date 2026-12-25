"""Runtime configuration, loaded from the environment."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Everything the app reads from the environment.

    A key is needed only once the agent layer runs, and only for the provider whose models
    are chosen. The strategy engine and data layer work without any credentials at all.
    """

    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    google_api_key: str | None = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY"))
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

    def require_google_key(self) -> str:
        if not self.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Create a free key at "
                "https://aistudio.google.com/apikey and add it to .env."
            )
        return self.google_api_key

    def require_key_for(self, model: str) -> str:
        """The key for whichever provider serves ``model``."""
        return self.require_google_key() if is_gemini(model) else self.require_anthropic_key()


def is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


settings = Settings()
