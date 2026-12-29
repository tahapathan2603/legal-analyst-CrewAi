"""Bounded retries of the findings step, what is sent back, and its diagnostics. Offline:
the real CrewAI agent, task and guardrail, a ScriptedLLM and recorded India Code text."""

import json

import pytest

from src.agents.legal_researcher import create_legal_researcher
from src.flows.legal_research_flow import LegalResearchFlowError
from src.guardrails.research_findings import find_evidence_problems
from src.schemas.research_findings import ResearcherAnswer, ResearchFindingsDraft
from src.tasks import legal_research as lr
from src.tasks.legal_research import (
    FEEDBACK_LIMIT_CHARS,
    MAX_ANSWERS,
    PROMPT_TOKEN_LIMIT,
    TEXT_BUDGET_CHARS,
    FindingsRejectedError,
    create_findings_task,
    estimate_request_tokens,
    format_corrections,
    recorded_evidence,
    run_legal_research,
)
from tests.acts import S18_EXCERPT, S18_URL, S74_URL, make_flow, read_sections, rera_findings
from tests.helpers import scripted_answer as answer
from tests.test_legal_researcher import ScriptedLLM

UNIQUE_STATEMENT = "ZZ-UNIQUE-REJECTED-STATEMENT-" + "x" * 400  # marks the rejected answer


def bad_quote_findings() -> dict:
    data = rera_findings()
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = (
        "the promoter shall refund the whole amount ... with interest at twelve per cent"
    )
    data["question_results"][0]["findings"][0]["statement"] = UNIQUE_STATEMENT
    return data


def run_research(plan, replies, diagnostics=None):
    llm = ScriptedLLM(replies)
    run = run_legal_research(create_legal_researcher(llm=llm), plan, read_sections(plan, "19", "18"), diagnostics=diagnostics)
    return run, llm


# --- Retry and token management --------------------------------------------------


def test_rejected_findings_are_retried_and_then_accepted(rera_plan):
    run, llm = run_research(rera_plan, [answer(bad_quote_findings()), answer(rera_findings())])
    assert [a.outcome for a in run.diagnostics] == ["rejected", "accepted"]
    assert S18_EXCERPT in run.findings.question_results[0].findings[0].supporting_excerpt  # the whole passage, from code
    retry_prompt = llm.prompts[-1]
    assert "CORRECTIONS REQUIRED" in retry_prompt
    assert "E999 is not the id of any passage shown" in retry_prompt
    assert "at twelve per cent" not in retry_prompt  # the invented wording is never sent back
    assert "he shall be liable on demand to the allottees" in retry_prompt  # evidence still there
    assert rera_plan.research_questions[0].question in retry_prompt        # and the questions


def test_retry_does_not_resend_the_rejected_answer(rera_plan):
    run, llm = run_research(rera_plan, [answer(bad_quote_findings()), answer(rera_findings())])
    first, retry = llm.prompts[-2], llm.prompts[-1]
    assert UNIQUE_STATEMENT not in retry  # only its first words, to say which finding is meant
    assert "Previous result" not in retry
    assert len(retry) - len(first) <= FEEDBACK_LIMIT_CHARS + 400  # only the corrections were added


def test_retry_request_estimate_stays_bounded(rera_plan):
    run, llm = run_research(rera_plan, [answer(bad_quote_findings()), answer(rera_findings())])
    first, retry = run.diagnostics
    assert retry.estimated_tokens <= PROMPT_TOKEN_LIMIT
    assert retry.estimated_tokens - first.estimated_tokens <= (FEEDBACK_LIMIT_CHARS + 400) / lr.CHARS_PER_TOKEN + 1
    assert retry.corrections_sent == format_corrections(first.feedback)


def test_corrections_are_capped():
    problems = [f"Q{n} finding citing X, s. {n}: supporting_excerpt does not appear " + "y" * 500 for n in range(30)]
    items = format_corrections(problems)
    assert sum(len(i) for i in items) <= FEEDBACK_LIMIT_CHARS + 80
    assert all(len(i) <= lr.FEEDBACK_ITEM_CHARS for i in items[:-1])
    assert items[-1].startswith("(and ")


@pytest.mark.usefixtures("nothing_added")
def test_oversized_request_is_fitted_before_sending(rera_plan, monkeypatch):
    """If the estimate is over the limit, the statutory text gets a smaller share before
    anything is sent, and what is left out is named."""
    monkeypatch.setattr(lr, "PROMPT_TOKEN_LIMIT", 2300)
    run, llm = run_research(rera_plan, [answer(rera_findings())])
    attempt = run.diagnostics[0]
    assert attempt.outcome == "accepted"
    assert lr.MIN_TEXT_BUDGET <= attempt.text_budget < TEXT_BUDGET_CHARS
    assert attempt.estimated_tokens <= 2300
    assert "PARTLY SHOWN; not shown:" in llm.prompts[-1]
    assert any(l.startswith("Only part of a section was reviewed") for l in run.findings.limitations)


def test_estimate_matches_the_request_actually_sent(rera_plan):
    """The estimate counts the prompt CrewAI really sends (plus the schema)."""
    run, llm = run_research(rera_plan, [answer(rera_findings())])
    sent_chars = len(llm.prompts[-1]) + len(json.dumps(ResearcherAnswer.model_json_schema()))
    assert abs(run.diagnostics[0].estimated_tokens - sent_chars / lr.CHARS_PER_TOKEN) < 150


def test_repeated_rejection_terminates_cleanly(rera_plan):
    replies = [answer(bad_quote_findings())] * (MAX_ANSWERS + 2)
    diagnostics = []
    with pytest.raises(FindingsRejectedError) as raised:
        run_research(rera_plan, replies, diagnostics=diagnostics)
    assert len(raised.value.attempts) == MAX_ANSWERS
    assert [a.outcome for a in diagnostics] == ["rejected"] * MAX_ANSWERS  # caller keeps them
    assert "E999 is not the id" in str(raised.value)


def test_flow_fails_cleanly_and_keeps_diagnostics(rera_plan):
    replies = [rera_plan] + [answer(bad_quote_findings())] * MAX_ANSWERS
    flow, llm = make_flow(replies)
    with pytest.raises(LegalResearchFlowError, match="No usable findings after 2 answer"):
        flow.kickoff(inputs={"query": rera_plan.original_query})
    state = flow.state
    assert (state.status, state.failed_step, state.findings) == ("failed", "research_plan", None)
    assert [a.outcome for a in state.findings_diagnostics] == ["rejected"] * MAX_ANSWERS
    assert len([c for c in llm.calls if c["task"] == "legal_findings"]) == MAX_ANSWERS  # bounded


def test_a_413_repeats_the_same_request_with_all_its_evidence(rera_plan, waits):
    """Phase 8: halving the text after a 413 removed RERA s.18(1), the answer to the question."""
    class TooLarge(Exception):
        status_code = 413
    run, llm = run_research(rera_plan, [TooLarge("Request too large"), answer(rera_findings())])
    assert llm.prompts[0] == llm.prompts[1] and "he shall be liable on demand to the allottees" in llm.prompts[1]
    [attempt] = run.diagnostics
    assert [(c.outcome, c.waited_seconds) for c in attempt.calls] == [("request_too_large", 5.0), ("ok", 0)] and waits == [5.0]


# --- Diagnostics ---------------------------------------------------------------------


def test_rejected_output_is_kept_for_debugging(rera_plan):
    run, llm = run_research(rera_plan, [answer(bad_quote_findings()), answer(rera_findings())])
    rejected = run.diagnostics[0]
    assert rejected.attempt == 1 and rejected.outcome == "rejected"
    assert rejected.rejected_output["question_results"][0]["findings"][0]["statement"] == UNIQUE_STATEMENT
    assert "original_query" not in rejected.rejected_output  # the user's query is not copied
    assert any("E999 is not the id" in f for f in rejected.feedback)
    assert {(e.section, e.source_url) for e in rejected.evidence} >= {("74", S74_URL), ("18", S18_URL)}
    assert rejected.estimated_tokens > 0 and rejected.text_budget == TEXT_BUDGET_CHARS
    assert run.diagnostics[1].attempt == 2 and run.diagnostics[1].rejected_output is None


def test_diagnostics_are_separate_from_findings_and_hold_no_secrets(rera_plan):
    replies = [rera_plan, answer(bad_quote_findings()), answer(rera_findings())]
    flow, llm = make_flow(replies)
    flow.kickoff(inputs={"query": rera_plan.original_query})
    findings_json = flow.state.findings.model_dump_json()
    assert UNIQUE_STATEMENT not in findings_json and "rejected" not in findings_json
    diagnostics_json = json.dumps([a.model_dump() for a in flow.state.findings_diagnostics])
    assert UNIQUE_STATEMENT in diagnostics_json
    for secret_marker in ("gsk_", "api_key", "Authorization", "GROQ"):
        assert secret_marker not in diagnostics_json


# --- Quote and evidence checks remain strict ------------------------------------------


@pytest.mark.parametrize("excerpt", [
    "to return the amount received by him ... with interest at such rate",            # ellipsis
    "to return the amount received by him in respect of that apartment with interest",  # joined passages
    "to return the money received by him in respect of that apartment, plot, building",  # one word changed
    "return the amount",                                                                # too short
])
def test_quote_checks_are_unchanged(rera_plan, excerpt):
    evidence = recorded_evidence(rera_plan, read_sections(rera_plan, "19", "18").results)
    data = rera_findings()
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = excerpt
    problems = find_evidence_problems(ResearchFindingsDraft.model_validate(data), rera_plan,
                                      evidence)
    assert any("supporting_excerpt" in p for p in problems)


def test_the_retry_is_checked_as_strictly_as_the_first(rera_plan):
    with pytest.raises(FindingsRejectedError):
        run_research(rera_plan, [answer(bad_quote_findings()), answer(bad_quote_findings()), answer(rera_findings())])


def test_findings_task_still_has_the_evidence_guardrail(rera_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    task = create_findings_task(agent, rera_plan, read_sections(rera_plan))
    assert task.guardrail is not None and task.guardrail_max_retries == 0
    assert estimate_request_tokens(task, agent) <= PROMPT_TOKEN_LIMIT
