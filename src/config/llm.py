"""Shared CrewAI LLM configuration. The provider is chosen in src/config/settings.py."""

from crewai import LLM

from src.config.llm_requests import ModelClient
from src.config.settings import get_settings


def get_llm(
    temperature: float = 0.2,
    max_completion_tokens: int = 8192,
    reasoning_effort: str | None = None,
) -> LLM:
    """Build a CrewAI LLM that talks to the configured provider (Groq, SambaNova or OpenRouter).

    None is a native CrewAI provider, but their APIs are OpenAI-compatible,
    so we use CrewAI's built-in OpenAI client pointed at the provider's base_url.
    Nothing else depends on the provider: the request is otherwise the same.

    provider="openai" (not custom_openai=True) is deliberate: custom_openai
    strips a leading "openai/" from the model name, but Groq's model id is
    literally "openai/gpt-oss-120b" and must be sent unchanged.

    max_completion_tokens: gpt-oss is a reasoning model and its hidden reasoning
    tokens count toward this budget. Without an explicit value, Groq stopped
    output near 2048 tokens; structured plans (measured on gpt-oss-20b) need
    ~2.7-3.5k at the default (medium) reasoning effort, so JSON was truncated
    and rejected (json_validate_failed).

    reasoning_effort: "low" | "medium" | "high", or None for the model default
    (medium). Lower effort uses fewer tokens (Groq free tier: 8000 tokens/min).
    """
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    settings = get_settings()
    if settings.extra_body:
        extra["extra_body"] = settings.extra_body
    llm = LLM(
        model=settings.model,
        provider="openai",
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        timeout=120,
        max_retries=0,  # all retries are made, limited and recorded in src/config/llm_errors.py
        **extra,
    )
    # Every request leaves through ModelClient, which counts, spaces and reuses them
    # (src/config/llm_requests.py). CrewAI's own setting for this, client_params, would hand the
    # same client to its async side too, which refuses it. We only make sync calls. _client is
    # CrewAI's private name: tests/test_llm_requests.py fails if a later version renames it.
    llm._client = llm._client.with_options(http_client=ModelClient())
    return llm
