"""Phase 9: model request failures. Told apart, retried only when that can help,
always bounded. No network: Groq's responses are served by a patched httpx."""

import threading
from types import SimpleNamespace

import httpx
import pytest

from src.agents.legal_researcher import create_legal_researcher
from src.config import llm as llm_module
from src.config.llm_errors import (
    MAX_CALLS,
    LLMCallBudget,
    LLMStopped,
    classify_llm_error,
    error_chain,
    redact,
)
from src.flows.legal_research_flow import LegalResearchFlowError
from src.tasks.legal_research import run_legal_research
from tests.acts import lead, make_flow, read_sections, with_leads
from tests.test_legal_researcher import ScriptedLLM, final, findings_dict, s74_plan  # noqa: F401

FAKE_KEY = "gsk_" + "notarealkey123456"
DAILY = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_abc123` service tier `on_demand` on "
         "tokens per day (TPD): Limit 200000, Used 197500, Requested 4900. Please try again in 17m16.8s.")
MINUTE = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_abc123` on tokens per minute (TPM): "
          "Limit 8000, Used 7000, Requested 4000. Please try again in 22.5s.")
SIZE = "Request too large for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000, Requested 8221"


class ApiError(Exception):
    def __init__(self, status, message, headers=None):
        super().__init__(f"Error code: {status} - {message}")
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


# --- Classification ------------------------------------------------------------------


@pytest.mark.parametrize("error,kind,wait", [
    (ApiError(429, DAILY), "quota_exhausted", 1036.8),
    (ApiError(429, MINUTE), "rate_limited", 22.5),
    (ApiError(429, "slow down", {"retry-after": "7"}), "rate_limited", 7.0),
    (ApiError(429, "slow down", {"retry-after": "900"}), "quota_exhausted", 900.0),
    (ApiError(413, SIZE), "request_too_large", None),
    (ApiError(503, "unavailable"), "server_error", None),
    (httpx.ReadTimeout("timed out"), "timeout", None),
    (httpx.ConnectError("no route"), "network", None),
    (ApiError(400, "json_validate_failed"), "invalid_output", None),
    (ApiError(401, "invalid api key"), "other", None),
])
def test_errors_are_told_apart(error, kind, wait):
    failure = classify_llm_error(error)
    assert failure.kind == kind
    assert failure.retry_after == (pytest.approx(wait) if wait is not None else None)


def test_the_cause_is_found_through_wrappers():
    try:
        try:
            raise ApiError(413, SIZE)
        except ApiError as inner:
            raise RuntimeError("Task execution failed") from inner
    except RuntimeError as wrapped:
        assert classify_llm_error(wrapped).kind == "request_too_large"


def finishes(function, seconds=5):
    """Run `function` in a thread; fail if it does not come back (the Phase 8 freeze)."""
    out = []
    worker = threading.Thread(target=lambda: out.append(function()), daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), "still running: the error chain was followed forever"
    return out[0]


def test_an_error_that_is_its_own_cause_does_not_hang():
    """CrewAI runs `raise e from e`. Following causes blindly froze q09 for hours."""
    own = ApiError(429, DAILY)
    own.__cause__ = own
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert finishes(lambda: classify_llm_error(own)).kind == "quota_exhausted"
    assert finishes(lambda: error_chain(a)) == [a, b]


def test_secrets_are_removed():
    text = redact(f"key {FAKE_KEY} in organization `org_abc123`, Authorization: Bearer abc.def")
    assert FAKE_KEY not in text and "org_abc123" not in text and "abc.def" not in text


# --- The retry policy and the circuit breaker ----------------------------------------------


def request_from(*replies):
    replies = list(replies)

    def request():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    return request


@pytest.mark.parametrize("errors,kind,made,waited", [
    ([ApiError(429, DAILY)] * 9, "quota_exhausted", 1, []),                    # never retried
    ([ApiError(429, MINUTE)] * 9, "rate_limited", 3, [23.5, 23.5]),            # as long as asked
    ([ApiError(413, SIZE)] * 9, "request_too_large", 3, [5.0, 15.0]),
    ([ApiError(500, "x")] * 9, "server_error", 3, [2.0, 8.0]),
    ([httpx.ReadTimeout("t")] * 9, "timeout", 3, [2.0, 8.0]),
    ([ApiError(401, "x")] * 9, "other", 1, []),
])
def test_retries_are_bounded(errors, kind, made, waited, waits):
    with pytest.raises(LLMStopped) as stopped:
        LLMCallBudget().run("step", request_from(*errors))
    assert stopped.value.failure.kind == kind
    assert len(stopped.value.calls) == made and waits == waited


def test_a_retry_that_works_returns_the_result():
    calls = LLMCallBudget()
    assert calls.run("step", request_from(ApiError(500, "x"), ApiError(429, MINUTE), "done")) == "done"
    assert [c.outcome for c in calls.calls] == ["server_error", "rate_limited", "ok"]


def test_the_breaker_stops_a_run_whatever_the_reasons(waits):
    calls = LLMCallBudget()
    assert MAX_CALLS <= 10  # a run is one plan and at most two answers, plus retries
    for _ in range(MAX_CALLS):
        calls.run("step", request_from("ok"))
    with pytest.raises(LLMStopped) as stopped:
        calls.run("step", request_from("never sent"))
    assert stopped.value.failure.kind == "limit_reached" and len(calls.calls) == MAX_CALLS

    slow = LLMCallBudget(max_wait=30)
    with pytest.raises(LLMStopped):
        slow.run("step", request_from(*[ApiError(429, MINUTE)] * 5))
    assert slow.waited <= 30 and len(slow.calls) == 2


# --- Through the real CrewAI client and agent ------------------------------------------------


@pytest.fixture
def groq(monkeypatch):
    """The real CrewAI LLM and OpenAI client; httpx answers with `groq.status`."""
    state = SimpleNamespace(status=429, message=DAILY, requests=0)

    def send(self, request, **kwargs):
        state.requests += 1
        return httpx.Response(state.status, json={"error": {"message": state.message}}, request=request)
    monkeypatch.setattr("httpx.Client.send", send)
    monkeypatch.setattr(llm_module, "get_settings", lambda: SimpleNamespace(
        model="openai/gpt-oss-120b", api_key=FAKE_KEY, base_url="https://groq.invalid/openai/v1", extra_body={}))
    return state


@pytest.mark.parametrize("status,message,kind,requests", [
    (429, DAILY, "quota_exhausted", 1),    # froze q05 and q09 in Phase 8
    (413, SIZE, "request_too_large", 3),   # and no hidden client retries on top
    (500, "internal", "server_error", 3),
])
def test_the_real_client_stops_cleanly(groq, s74_plan, status, message, kind, requests):  # noqa: F811
    run = read_sections(s74_plan)
    groq.status, groq.message, groq.requests = status, message, 0

    def go():
        try:
            run_legal_research(create_legal_researcher(), s74_plan, run)
        except LLMStopped as stopped:
            return stopped
    stopped = finishes(go, 30)
    assert stopped.failure.kind == kind and groq.requests == requests
    assert "org_abc123" not in str(stopped) and FAKE_KEY not in str(stopped)


@pytest.mark.parametrize("answers,sent,outcome", [
    (["PLAN"], 1, "ok"),
    (["", "PLAN"], 3, "ok"),               # q08 in Phase 10.4: three sent, only one was recorded then
    ([""], 4, "other"),
    (['{"cut": "off'], 1, "invalid_output"),  # not asked again
])
def test_crewais_repeats_of_an_empty_answer_are_recorded(groq, monkeypatch, s74_plan, answers, sent, outcome):  # noqa: F811
    """It repeats them inside one task run, without telling us. The door sees every one (Phase 10.6)."""
    from src.agents.query_analyst import create_query_analyst
    from src.tasks.query_analysis import create_query_analysis_task

    def send(self, request, **kwargs):
        text = answers[min(groq.requests, len(answers) - 1)]
        groq.requests += 1
        return httpx.Response(200, request=request, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": s74_plan.model_dump_json() if text == "PLAN" else text}}]})
    monkeypatch.setattr("httpx.Client.send", send)
    calls = LLMCallBudget()
    task = create_query_analysis_task(create_query_analyst())
    task.interpolate_inputs_and_add_conversation_history({"query": s74_plan.original_query})
    try:
        calls.run("analyse_query", task.execute_sync)
    except LLMStopped:
        pass
    assert (groq.requests, [c.outcome for c in calls.calls]) == (sent, ["repeated"] * (sent - 1) + [outcome])


# --- What the Flow reports ---------------------------------------------------------------------


def test_the_flow_ends_with_a_failure_report(s74_plan, waits):  # noqa: F811
    flow, llm = make_flow([s74_plan, ApiError(429, DAILY)])
    with pytest.raises(LegalResearchFlowError):
        flow.kickoff(inputs={"query": s74_plan.original_query})
    f = flow.state.failure
    assert (f.kind, f.step, f.can_retry_later) == ("quota_exhausted", "research_plan", True)
    assert f.retry_after_seconds == pytest.approx(1036.8) and waits == []
    assert f.completed_steps == ["analyse_query", "choose_sections"]
    assert len(f.evidence_retrieved) == 1 and f.evidence_retrieved[0].endswith("s. 74")
    assert [(c.step, c.outcome) for c in f.calls] == [
        ("analyse_query", "ok"), ("pick_sections", "ok"), ("research_plan", "quota_exhausted")]
    assert "tokens per day" in f.original_error and "org_abc123" not in flow.state.model_dump_json()
    assert flow.state.retrieval is not None and flow.state.findings is None


def test_an_analyst_failure_is_reported_too(s74_plan):  # noqa: F811
    flow, llm = make_flow([ApiError(503, "down")] * 9)
    with pytest.raises(LegalResearchFlowError):
        flow.kickoff(inputs={"query": s74_plan.original_query})
    f = flow.state.failure
    assert (f.kind, f.step, f.completed_steps, len(f.calls)) == ("server_error", "analyse_query", [], 3)


def test_a_first_answer_survives_a_failed_second_request(s74_plan):  # noqa: F811
    """Q1 is good, Q2 loses its finding, and the corrected retry hits the daily quota."""
    data = findings_dict()
    data["question_results"][1].update(status="answered", unanswered_reason=None, findings=[
        {"statement": "Courts decide.", "act_name": "x", "section": "1", "supporting_excerpt": "nowhere to be found at all"}])
    agent = create_legal_researcher(llm=ScriptedLLM([final(data), ApiError(429, DAILY)]))
    run = run_legal_research(agent, s74_plan, read_sections(s74_plan))
    assert run.findings.question_results[0].findings and not run.findings.question_results[1].findings
    assert [a.outcome for a in run.diagnostics] == ["partly_accepted", "failed"]
    assert any("this report uses the first answer" in l for l in run.findings.limitations)


def test_a_used_up_day_while_choosing_leaves_the_choice_to_code(rera_plan, waits):
    """The run goes on: the sections are read without the model, and the report will say so."""
    plan = with_leads(rera_plan, [lead()])  # no section named, so only a choice can give text
    flow, llm = make_flow([plan, ApiError(429, DAILY), ApiError(429, DAILY)], read=None)
    with pytest.raises(LegalResearchFlowError):
        flow.kickoff(inputs={"query": plan.original_query})
    f = flow.state.failure
    assert f.step == "research_plan" and [(c.step, c.outcome) for c in f.calls] == [
        ("analyse_query", "ok"), ("pick_sections", "quota_exhausted"), ("research_plan", "quota_exhausted")]
    assert flow.state.retrieval.picker.chosen_by == "words" and f.evidence_retrieved and waits == []
