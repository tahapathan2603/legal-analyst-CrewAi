"""Application settings loaded from the environment (.env in the project root)."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# src/config/settings.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

_PLACEHOLDER_KEY = "your_groq_api_key_here"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    groq_base_url: str

    def __repr__(self) -> str:
        # Never let the key leak into logs, tracebacks or print().
        return (
            f"Settings(groq_api_key='***', groq_model={self.groq_model!r}, "
            f"groq_base_url={self.groq_base_url!r})"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once; later calls reuse the result.

    Raises ValueError if the Groq API key is missing or still the placeholder.
    """
    load_dotenv(ENV_FILE)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == _PLACEHOLDER_KEY:
        raise ValueError(
            f"GROQ_API_KEY is missing. Copy .env.example to {ENV_FILE.name} "
            "and add your Groq API key."
        )

    return Settings(
        groq_api_key=api_key,
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    )
