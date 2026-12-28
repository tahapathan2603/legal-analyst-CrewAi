"""Phase 10.6: the one door every model request leaves by. Reuse, spacing and counting.
No network: the provider's answers are served by a patched httpx, below our own client."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

import scripts.saved_answers as saved_script
import src.config.llm_requests as door
from src.config import llm as llm_module
from src.config.llm_errors import LLMCallBudget, LLMFailure, LLMStopped, explain
from src.config.llm_requests import Pace, SavedAnswers
from src.config.settings import get_settings

KEY = "gsk_" + "notarealkey123456"
PLENTY = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "8000"}


class Provider:
    def __init__(self):
        self.asked: list[httpx.Request] = []
        self.text, self.finish, self.status, self.headers = "an answer", "stop", 200, {}

    def send(self, client, request, **kwargs):
        self.asked.append(request)
        body = {"error": {"message": "down"}} if self.status != 200 else {
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": self.finish, "message": {"role": "assistant", "content": self.text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        return httpx.Response(self.status, request=request, headers=self.headers, json=body)


@pytest.fixture
def provider(monkeypatch):
    p = Provider()
    monkeypatch.setattr("httpx.Client.send", lambda client, request, **kw: p.send(client, request, **kw))
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("LLM_CACHE", "on")
    get_settings.cache_clear()
    yield p
    get_settings.cache_clear()


def ask(prompt="What is s. 74?", calls=None, **settings):
    calls = calls or LLMCallBudget()
    llm = llm_module.get_llm(**settings)
    return calls.run("step", lambda: llm.call([{"role": "user", "content": prompt}])), calls


# --- Reuse ---------------------------------------------------------------------------------


def test_an_identical_request_is_not_sent_twice(provider):
    first, _ = ask()
    provider.text = "another answer"
    second, calls = ask()
    assert first == second == "an answer" and len(provider.asked) == 1
    assert (calls.sent, calls.reused, calls.calls[0].reused) == (0, 1, True)


@pytest.mark.parametrize("change", [
    {"prompt": "What is s. 73?"}, {"temperature": 0.9}, {"reasoning_effort": "low"}, {"max_completion_tokens": 100}])
def test_a_changed_request_is_sent(provider, change):
    ask()
    ask(**change)
    assert len(provider.asked) == 2


@pytest.mark.parametrize("name,value", [("GROQ_MODEL", "openai/gpt-oss-20b"), ("GROQ_BASE_URL", "https://example.org/v1")])
def test_another_model_or_provider_is_asked(provider, monkeypatch, name, value):
    ask()
    monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    ask()
    assert len(provider.asked) == 2


def test_no_key_and_no_question_is_stored(provider):
    ask("My name is Asha")
    file, = SavedAnswers().files()
    assert KEY in provider.asked[0].headers["authorization"]
    for text in (KEY, "authorization", "Asha"):
        assert text.lower() not in file.read_text().lower() and text not in file.name
    assert set(json.loads(file.read_text())) == {"saved_at", "answer"}


@pytest.mark.parametrize("text,finish", [("", "stop"), ("half an ans", "length")])
def test_an_empty_or_cut_off_answer_is_not_saved(provider, text, finish):
    provider.text, provider.finish = text, finish
    try:
        ask()
    except LLMStopped:
        pass
    assert provider.asked and SavedAnswers().files() == []


def test_an_answer_the_step_could_not_use_is_not_saved(provider):
    llm = llm_module.get_llm()

    def step():
        llm.call([{"role": "user", "content": "q"}])
        raise ValueError("failed guardrail")
    with pytest.raises(LLMStopped):
        LLMCallBudget().run("step", step)
    assert len(provider.asked) == 1 and SavedAnswers().files() == []


def test_an_old_or_damaged_answer_is_asked_again(provider):
    ask()
    file, = SavedAnswers().files()
    saved = json.loads(file.read_text())
    file.write_text(json.dumps(saved | {"saved_at": (datetime.now(UTC) - timedelta(days=31)).isoformat()}))
    ask()
    assert len(provider.asked) == 2
    file.write_text('{"saved_at": "20')
    ask()
    assert len(provider.asked) == 3


def test_fresh_asks_again_and_saves_and_off_does_neither(provider, monkeypatch):
    ask()
    provider.text = "newer"
    monkeypatch.setenv("LLM_CACHE", "off")
    assert ask()[0] == "newer"
    monkeypatch.setenv("LLM_CACHE", "on")
    assert ask()[0] == "an answer"
    monkeypatch.setenv("LLM_CACHE", "fresh")
    assert ask()[0] == "newer"
    monkeypatch.setenv("LLM_CACHE", "on")
    assert ask()[0] == "newer" and len(provider.asked) == 3


def test_a_wrong_setting_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_CACHE", "yes")
    with pytest.raises(ValueError, match="on, fresh or off"):
        door.mode()


def test_a_request_outside_a_run_is_always_sent(provider):
    """The smoke test asks whether the provider answers: a saved answer would be a lie."""
    for _ in range(2):
        llm_module.get_llm().call([{"role": "user", "content": "q"}])
    assert len(provider.asked) == 2 and SavedAnswers().files() == []


def test_a_stopped_run_resumes_for_free(provider):
    """Step 1 worked, step 2 did not. The next run pays for step 2 only."""
    ask("step 1")
    provider.status = 401
    with pytest.raises(LLMStopped):
        ask("step 2")
    provider.status = 200
    calls = LLMCallBudget()
    ask("step 1", calls)
    ask("step 2", calls)
    assert (calls.reused, calls.sent, len(provider.asked)) == (1, 1, 3)


def test_the_answers_can_be_listed_and_deleted(provider, monkeypatch, capsys):
    ask()
    other = door.ANSWERS_DIR / "notes.txt"
    other.write_text("not ours")
    monkeypatch.setattr("sys.argv", ["saved_answers"])
    assert saved_script.main() == 0 and "1 saved answers" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["saved_answers", "--clear"])
    assert saved_script.main() == 0 and "Deleted 1" in capsys.readouterr().out
    assert SavedAnswers().files() == [] and other.exists()


# --- Counting --------------------------------------------------------------------------------


def test_crewais_own_repeats_count_and_stop_at_the_limit(provider):
    llm, calls = llm_module.get_llm(), LLMCallBudget(max_calls=3)

    def step():  # one step that asks five times without telling us
        for i in range(5):
            llm.call([{"role": "user", "content": f"q{i}"}])
    with pytest.raises(LLMStopped) as stopped:
        calls.run("step", step)
    assert len(provider.asked) == calls.sent == 3
    assert stopped.value.failure.kind == "limit_reached"
    assert [c.outcome for c in calls.calls] == ["repeated", "repeated", "limit_reached"]


def test_saved_answers_do_not_count_towards_the_limit(provider):
    ask()
    calls = LLMCallBudget(max_calls=1)
    for _ in range(3):
        ask(calls=calls)
    ask("a new question", calls)
    assert (calls.reused, calls.sent) == (3, 1)


# --- Spacing ---------------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(door, "pace", Pace(clock=lambda: now[0]))
    return now


def test_pace_waits_for_room_and_no_longer(clock):
    pace = door.pace
    assert pace.wait_for(12_900) == 0  # nothing known yet
    pace.note(httpx.Headers(PLENTY | {"x-ratelimit-remaining-tokens": "300"}))
    # 12,900 characters are 3,000 tokens, plus 500: 3,200 more are needed at 8,000 a minute
    assert pace.wait_for(12_900) == pytest.approx(24)
    clock[0] = 10
    assert pace.wait_for(12_900) == pytest.approx(14)
    clock[0] = 30
    assert pace.wait_for(12_900) == 0
    clock[0] = 0
    assert pace.wait_for(10_000_000) == pytest.approx(57.75)  # never more than a full allowance


@pytest.mark.parametrize("headers", [{}, {"x-ratelimit-limit-tokens": "0", "x-ratelimit-remaining-tokens": "0"},
                                     {"x-ratelimit-limit-tokens": "many", "x-ratelimit-remaining-tokens": "1"}])
def test_a_provider_that_does_not_say_is_not_waited_for(headers):
    pace = Pace()
    pace.note(httpx.Headers(headers))
    assert pace.wait_for(50_000) == 0


def test_the_second_request_waits_and_the_wait_is_recorded(provider, clock, waits):
    provider.headers = PLENTY | {"x-ratelimit-remaining-tokens": "0"}
    calls = LLMCallBudget()
    ask("one", calls)
    assert waits == []
    ask("two", calls)
    assert len(waits) == 1 and 3 < waits[0] < 6
    assert calls.calls[1].spaced_seconds == pytest.approx(waits[0], abs=0.1) and calls.waited == waits[0]


def test_spacing_never_uses_more_than_the_runs_waiting_time(provider, clock, waits):
    provider.headers = PLENTY | {"x-ratelimit-remaining-tokens": "0"}
    calls = LLMCallBudget(max_wait=1)
    ask("one", calls)
    ask("two", calls)
    assert waits == [] and calls.sent == 2


def test_a_saved_answer_is_not_waited_for(provider, clock, waits):
    provider.headers = PLENTY | {"x-ratelimit-remaining-tokens": "0"}
    ask()
    ask()
    assert waits == []


# --- When to come back --------------------------------------------------------------------------


def test_a_used_up_day_says_when_to_try_again():
    text = explain(LLMFailure("quota_exhausted", 429, 3600.0, "m"))
    hour = f"{datetime.now() + timedelta(hours=1):%H:}"
    assert f"try again from about {hour}" in text
    assert "try again from" not in explain(LLMFailure("quota_exhausted", 402, None, "m"))
    assert "try again from" not in explain(LLMFailure("rate_limited", 429, 20.0, "m"))
