"""Application settings loaded from the environment (.env in the project root).

LLM_PROVIDER chooses who runs the model: "groq" (default), "sambanova" or "openrouter". Each
provider keeps its own variables, so switching back is one line in .env.
"""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv

# src/config/settings.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Provider(NamedTuple):
    prefix: str  # of its variables: GROQ_API_KEY, GROQ_MODEL, GROQ_BASE_URL
    model: str
    base_url: str
    extra_body: dict = {}  # sent with every request


# The same model, GPT-OSS 120B, under each provider's own name for it.
PROVIDERS = {
    "groq": Provider("GROQ", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1"),
    "sambanova": Provider("SAMBANOVA", "gpt-oss-120b", "https://api.sambanova.ai/v1"),
    # OpenRouter passes requests on to other companies. Without this it may choose one that
    # ignores our response_format or runs a compressed model. Groq only: the same host as
    # the direct setting above, so results stay comparable.
    "openrouter": Provider("OPENROUTER", "openai/gpt-oss-120b", "https://openrouter.ai/api/v1",
                           {"provider": {"only": ["groq"], "require_parameters": True}}),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    api_key: str
    model: str
    base_url: str
    extra_body: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        # Never let the key leak into logs, tracebacks or print().
        return f"Settings(provider={self.provider!r}, api_key='***', model={self.model!r}, base_url={self.base_url!r})"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once; later calls reuse the result.

    Raises ValueError if the provider is unknown, or its API key is missing or still
    the placeholder. It never falls back to the other provider.
    """
    load_dotenv(ENV_FILE)

    name = os.getenv("LLM_PROVIDER", "").strip().lower() or "groq"
    if name not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}.")
    provider = PROVIDERS[name]
    api_key = os.getenv(f"{provider.prefix}_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise ValueError(f"{provider.prefix}_API_KEY is missing. Add it to {ENV_FILE.name} (see .env.example).")

    return Settings(
        provider=name,
        api_key=api_key,
        model=os.getenv(f"{provider.prefix}_MODEL", "").strip() or provider.model,
        base_url=os.getenv(f"{provider.prefix}_BASE_URL", "").strip() or provider.base_url,
        extra_body=provider.extra_body,
    )


def configured_keys() -> list[str]:
    """Every provider key in the environment, so that it can be removed from texts we save."""
    return [key for p in PROVIDERS.values() if len(key := os.getenv(f"{p.prefix}_API_KEY", "").strip()) >= 8]
