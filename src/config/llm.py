"""Shared CrewAI LLM configuration for Groq."""

from crewai import LLM

from src.config.settings import get_settings


def get_llm(
    temperature: float = 0.2,
    max_completion_tokens: int = 8192,
    reasoning_effort: str | None = None,
) -> LLM:
    """Build a CrewAI LLM that talks to Groq.

    Groq is not a native CrewAI provider, but its API is OpenAI-compatible,
    so we use CrewAI's built-in OpenAI client pointed at Groq's base_url.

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
    return LLM(
        model=settings.groq_model,
        provider="openai",
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        timeout=120,
        max_retries=0,  # all retries are made, limited and recorded in src/config/llm_errors.py
        **extra,
    )
