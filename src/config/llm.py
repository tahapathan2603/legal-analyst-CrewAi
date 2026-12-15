"""Shared CrewAI LLM configuration for Groq."""

from crewai import LLM

from src.config.settings import get_settings


def get_llm(temperature: float = 0.2) -> LLM:
    """Build a CrewAI LLM that talks to Groq.

    Groq is not a native CrewAI provider, but its API is OpenAI-compatible,
    so we use CrewAI's built-in OpenAI client pointed at Groq's base_url.

    provider="openai" (not custom_openai=True) is deliberate: custom_openai
    strips a leading "openai/" from the model name, but Groq's model id is
    literally "openai/gpt-oss-20b" and must be sent unchanged.
    """
    settings = get_settings()
    return LLM(
        model=settings.groq_model,
        provider="openai",
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        temperature=temperature,
        timeout=120,
    )
