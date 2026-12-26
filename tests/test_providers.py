"""Switching the model provider changes where a request goes, and nothing else. Offline."""

import json

import httpx
import pytest

from src.config import settings as settings_module
from src.config.llm import get_llm
from src.config.llm_errors import LLMCallBudget, LLMStopped, redact
from src.config.settings import configured_keys, get_settings
from src.tasks.section_picker import SectionPicks

GROQ_KEY, SAMBANOVA_KEY, OPENROUTER_KEY = "gsk_" + "groqkey123456", "0a1b2c3d-" + "not-a-real-key", "sk-or-v1-" + "notreal123"
ANSWER = {"picks": [{"question_id": "Q1", "core": ["A1-18"], "supporting": []}]}


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """Made-up keys, and never the real .env."""
    monkeypatch.setattr(settings_module, "load_dotenv", lambda *_: None)
    for name in ("LLM_PROVIDER", *(f"{p.prefix}_{v}" for p in settings_module.PROVIDERS.values() for v in ("MODEL", "BASE_URL"))):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("SAMBANOVA_API_KEY", SAMBANOVA_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def use(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    get_settings.cache_clear()


def sent(monkeypatch, provider, status=200, headers=None):
    """What the real CrewAI client sends for one structured request."""
    use(monkeypatch, provider)
    requests = []

    def send(self, request, **_):
        requests.append(request)
        body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(ANSWER)}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}
        return httpx.Response(status, json=body if status == 200 else {"error": {"message": "Rate limit exceeded"}},
                              headers=headers, request=request)

    monkeypatch.setattr("httpx.Client.send", send)
    llm, calls = get_llm(temperature=0, max_completion_tokens=3000, reasoning_effort="low"), LLMCallBudget()
    try:
        return calls.run("step", lambda: llm.call("Choose.", response_model=SectionPicks)), requests, calls
    except LLMStopped as stopped:
        return stopped, requests, calls


def test_only_the_address_the_key_and_the_models_name_differ(monkeypatch):
    seen = {}
    for provider in ("groq", "sambanova", "openrouter"):
        answer, [request], _ = sent(monkeypatch, provider)
        parsed = answer if isinstance(answer, SectionPicks) else SectionPicks.model_validate_json(answer)
        assert parsed.model_dump() == ANSWER
        seen[provider] = (str(request.url), request.headers["authorization"], json.loads(request.content))
    groq, sambanova, openrouter = seen["groq"], seen["sambanova"], seen["openrouter"]
    assert groq[:2] == ("https://api.groq.com/openai/v1/chat/completions", f"Bearer {GROQ_KEY}")
    assert sambanova[:2] == ("https://api.sambanova.ai/v1/chat/completions", f"Bearer {SAMBANOVA_KEY}")
    assert openrouter[:2] == ("https://openrouter.ai/api/v1/chat/completions", f"Bearer {OPENROUTER_KEY}")
    assert openrouter[2].pop("provider") == {"only": ["groq"], "require_parameters": True}  # who it may pass it on to
    assert openrouter[2] == groq[2]
    assert (groq[2].pop("model"), sambanova[2].pop("model")) == ("openai/gpt-oss-120b", "gpt-oss-120b")
    assert groq[2] == sambanova[2]
    assert groq[2]["response_format"]["type"] == "json_schema" and groq[2]["reasoning_effort"] == "low"


def test_groq_stays_the_default(monkeypatch):
    assert get_settings().provider == "groq"
    use(monkeypatch, " SambaNova ")
    assert get_settings().provider == "sambanova"


@pytest.mark.parametrize("key", ["", "your_sambanova_api_key_here"])
def test_a_missing_key_is_an_error_not_a_silent_use_of_the_other_provider(monkeypatch, key):
    monkeypatch.setenv("SAMBANOVA_API_KEY", key)
    use(monkeypatch, "sambanova")
    with pytest.raises(ValueError, match="SAMBANOVA_API_KEY is missing"):
        get_settings()


def test_an_unknown_provider_is_an_error(monkeypatch):
    use(monkeypatch, "nobody")
    with pytest.raises(ValueError, match="groq, sambanova, openrouter"):
        get_settings()


def test_no_key_is_ever_shown(monkeypatch):
    use(monkeypatch, "sambanova")
    assert SAMBANOVA_KEY not in repr(get_settings()) and configured_keys() == [GROQ_KEY, SAMBANOVA_KEY, OPENROUTER_KEY]
    assert SAMBANOVA_KEY not in redact(f"bad key {SAMBANOVA_KEY}") and GROQ_KEY not in redact(f"bad key {GROQ_KEY}")


def test_no_credit_is_reported_as_such_and_not_retried(monkeypatch):
    stopped, seen, _ = sent(monkeypatch, "openrouter", 402)
    assert stopped.failure.kind == "quota_exhausted" and "credit is used up" in str(stopped) and len(seen) == 1


@pytest.mark.parametrize("left, kind, requests", [("0", "quota_exhausted", 1), ("7", "rate_limited", 3)])
def test_a_used_up_day_on_sambanova_is_not_retried(monkeypatch, left, kind, requests):
    stopped, seen, calls = sent(monkeypatch, "sambanova", 429, {"x-ratelimit-remaining-requests-day": left})
    assert (stopped.failure.kind, len(seen), len(calls.calls)) == (kind, requests, requests)
