"""Offline tests for the Phase 6 fixes to the researcher's Task 2.

They use the real plan and real India Code sections from the failed Phase 6
live run (tests/fixtures/research_plan_pune_phase6.json and
tests/fixtures/india_code/pune_flat_results.json). No Groq, no network.
"""

import json
import re
from pathlib import Path

import pytest
from openai.lib._pydantic import to_strict_json_schema

from src.agents.legal_researcher import create_legal_researcher
from src.guardrails.research_findings import find_evidence_problems, lookup_key
from src.schemas.research_findings import QuestionResult, ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.legal_research import (
    TEXT_BUDGET_CHARS,
    allocate_text_budget,
    build_retrieved_material,
    create_findings_task,
    create_retrieval_task,
    cut_text,
    is_request_too_large,
)
from tests.test_legal_researcher import (
    ICA,
    ScriptedLLM,
    fake_fetch,
    final,
    findings_dict,
    provision,
    report,
    run_researcher,
    s74_plan,  # noqa: F401  (pytest fixture)
    tool_call,
)
from tests.test_statute_retrieval import mock_client

FIXTURES = Path(__file__).parent / "fixtures"
RERA = "Real Estate (Regulation and Development) Act, 2016"
CPA = "Consumer Protection Act, 2019"
# What the researcher passed to the tool in the failed live run, in call order.
LIVE_LOOKUPS = [(ICA, "73"), (RERA, "18"), (ICA, "74"), ("Limitation Act, 1963", "5"), (CPA, "14")]


@pytest.fixture
def pune_plan() -> ResearchPlan:
    """Leads: ICA s.73, ICA s.74, RERA (no section), CPA (no section), Limitation s.5."""
    return ResearchPlan.model_validate_json((FIXTURES / "research_plan_pune_phase6.json").read_text())


@pytest.fixture
def live_results() -> list[StatuteRetrievalResult]:
    """The 5 real results, including RERA s.18 and CPA s.14, whose section
    numbers the researcher chose itself."""
    raw = json.loads((FIXTURES / "india_code" / "pune_flat_results.json").read_text())
    results = [StatuteRetrievalResult.model_validate(r) for r in raw]
    for result, (act, section) in zip(results, LIVE_LOOKUPS):
        result.requested_act, result.requested_section = act, section
    return results


class _Stop(Exception):
    pass


class CaptureLLM(ScriptedLLM):
    """Records the first request it is sent, then stops."""

    def call(self, messages, *args, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        raise _Stop


def task2_request(plan, results, text_budget=TEXT_BUDGET_CHARS) -> tuple[str, int]:
    """(prompt text, size in characters including the response_format schema)."""
    llm = CaptureLLM([])
    agent = create_legal_researcher(llm=llm)
    agent.tools = []
    with pytest.raises(Exception):
        create_findings_task(agent, plan, results, "notes", text_budget=text_budget).execute_sync()
    prompt = "".join(m["content"] for m in llm.messages)
    schema = json.dumps(to_strict_json_schema(ResearchFindings))
    return prompt, len(prompt) + len(schema)


def block_for(material: str, act: str, section: str) -> str:
    """One provision's block: from its header to the next block or list."""
    start = material.index(f"act_name: {act} | section: {section} |")
    rest = material[start + 1:]
    ends = [m.start() for m in re.finditer(r"\n\n(\[\d+\] act_name:|PLAN LEADS NOT LOOKED UP)", rest)]
    return material[start: start + 1 + ends[0]] if ends else material[start:]


# --- A. Reduced Task 2 context --------------------------------------------------------

def test_task2_prompt_contains_only_what_it_needs(pune_plan, live_results):
    prompt, _ = task2_request(pune_plan, live_results)
    for q in pune_plan.research_questions:
        assert q.question in prompt
    for issue in pune_plan.legal_issues:
        assert issue.issue in prompt
    assert "RETRIEVED PROVISIONS (exact tool results)" in prompt
    assert live_results[0].source_url in prompt
    # Not needed by Task 2, so no longer sent:
    assert "Format your final answer according to the following OpenAPI schema" not in prompt
    assert "JURISDICTION:" not in prompt
    assert pune_plan.provision_leads[0].reason not in prompt  # lead reasons
    assert "confidence" not in prompt


def test_task2_request_for_the_failed_live_case_fits_groq(pune_plan, live_results):
    """Groq counted ~1 token per 3 characters here and rejected 8,132+ tokens."""
    _, size = task2_request(pune_plan, live_results)
    assert size / 3 < 6000


def test_retry_after_413_sends_less(pune_plan, live_results):
    _, full = task2_request(pune_plan, live_results, TEXT_BUDGET_CHARS)
    _, half = task2_request(pune_plan, live_results, TEXT_BUDGET_CHARS // 2)
    assert half < full - 2000


# --- B. Long statutory sections -------------------------------------------------------

def test_budget_keeps_short_sections_whole():
    allocation = allocate_text_budget([9541, 3140, 584], 6000)
    assert allocation[2] == 584                      # short section shown in full
    assert sum(allocation) <= 6000
    assert abs(allocation[0] - allocation[1]) <= 1   # long ones share the rest fairly


def test_long_section_is_cut_at_a_line_break():
    text = "First clause of the section.\nSecond clause.\nIllustration (a) is long" + "x" * 100
    shown, complete = cut_text(text, 60)
    assert complete is False
    assert shown == "First clause of the section.\nSecond clause."
    assert cut_text("short", 60) == ("short", True)


def test_truncated_text_is_labelled_incomplete(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results)
    s73 = block_for(material, ICA, "73")
    assert "text_complete: false" in s73
    assert "[INCOMPLETE TEXT: only the first" in s73 and "of 9541 characters" in s73
    assert "Do not treat this as the complete section" in s73
    assert live_results[0].source_url in s73
    assert shown_complete[lookup_key(ICA, "73")] is False


def test_complete_text_has_no_incomplete_label(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results)
    s5 = block_for(material, "Limitation Act, 1963", "5")
    assert "text_complete: true" in s5 and "INCOMPLETE" not in s5
    assert live_results[3].text.strip()[-60:] in s5     # the whole text, to the end
    assert shown_complete[lookup_key("Limitation Act, 1963", "5")] is True


def test_footnotes_are_kept_when_text_is_cut(pune_plan, live_results):
    material, _ = build_retrieved_material(pune_plan, live_results)
    s74 = block_for(material, ICA, "74")
    assert "INCOMPLETE" in s74
    for footnote in live_results[2].footnotes:
        assert footnote in s74


def test_guardrail_checks_text_complete(s74_plan):
    shown = {lookup_key(ICA, "74"): False}
    claims_complete = ResearchFindings.model_validate(findings_dict(provisions=[provision(text_complete=True)]))
    problems = find_evidence_problems(claims_complete, s74_plan, fake_fetch, shown)
    assert any("text_complete must be false" in p for p in problems)

    shown = {lookup_key(ICA, "74"): True}
    claims_partial = ResearchFindings.model_validate(findings_dict(provisions=[provision(text_complete=False)]))
    problems = find_evidence_problems(claims_partial, s74_plan, fake_fetch, shown)
    assert any("text_complete must be true" in p for p in problems)


# --- C. Act-only leads and invented section numbers ----------------------------------

def test_retrieval_task_forbids_choosing_a_section(pune_plan):
    task = create_retrieval_task(create_legal_researcher(llm=ScriptedLLM([])), pune_plan)
    assert "never choose or guess a section number yourself" in task.description
    assert f"act_name: {RERA} | section: none given" in task.description


def test_act_only_leads_are_listed_as_not_attempted(pune_plan, live_results):
    material, _ = build_retrieved_material(pune_plan, live_results)
    not_looked_up = material.split("PLAN LEADS NOT LOOKED UP")[1]
    for act in (RERA, CPA):
        assert f"act_name: {act} | section: none given" in not_looked_up
    assert "so no search was done" in not_looked_up


def test_lookups_with_invented_sections_are_ignored(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results)
    retrieved = material.split("PLAN LEADS NOT LOOKED UP")[0]
    ignored = material.split("IGNORED LOOKUPS")[1]
    assert f"act_name: {RERA} | section: 18" not in retrieved
    assert f"act_name: {CPA} | section: 14" not in retrieved
    assert f"{RERA}, s. 18" in ignored and f"{CPA}, s. 14" in ignored
    assert lookup_key(RERA, "18") not in shown_complete


def test_guardrail_rejects_reporting_an_invented_section(s74_plan):
    data = findings_dict()
    data["provisions"].append({**provision(), "act_name": RERA, "section": "18", "from_plan": False})
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, fake_fetch)
    assert any("only plan leads that give both an Act and a section" in p for p in problems)


def test_act_name_matching_ignores_india_code_formatting():
    assert lookup_key("The Real Estate (Regulation and Development) Act, 2016.", "18") == lookup_key(RERA, "18")


# --- D. Explanations for partially answered questions --------------------------------

def test_partially_answered_rule_is_stated_up_front(pune_plan, live_results):
    prompt, _ = task2_request(pune_plan, live_results)
    assert "partially_answered: findings AND unanswered_reason are both required" in prompt
    description = QuestionResult.model_fields["unanswered_reason"].description
    assert description.startswith("REQUIRED when status is partially_answered or unanswered")


def test_partially_answered_without_reason_is_still_rejected(s74_plan):
    data = findings_dict(q1_status="partially_answered")
    data["question_results"][0]["unanswered_reason"] = None
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, fake_fetch)
    assert any("Q1 is 'partially_answered': unanswered_reason is required" in p for p in problems)


# --- E. Oversized requests (HTTP 413) -------------------------------------------------

class RequestTooLarge(Exception):
    """Shaped like Groq's 413 as the OpenAI client raises it."""

    status_code = 413


TOO_LARGE = RequestTooLarge("Error code: 413 - Request too large for model `openai/gpt-oss-120b`")


def test_request_too_large_is_recognised():
    assert is_request_too_large(TOO_LARGE)
    try:
        try:
            raise TOO_LARGE
        except RequestTooLarge as inner:
            raise RuntimeError("Task execution failed") from inner
    except RuntimeError as wrapped:
        assert is_request_too_large(wrapped)            # found through the cause chain
    assert not is_request_too_large(RuntimeError("Error code: 429 - rate limit"))


def test_researcher_does_not_resend_identical_requests():
    assert create_legal_researcher(llm=ScriptedLLM([])).max_retry_limit == 0


def test_oversized_task2_is_retried_once_with_less_text(s74_plan):
    smaller = findings_dict(provisions=[provision(text_complete=False)])  # s.74 (3,140 chars) is cut at 3,000
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), TOO_LARGE, final(smaller)], mock_client()
    )
    task2_calls = [c for c in llm.calls if c["task"] == "legal_findings"]
    assert len(task2_calls) == 2                       # not re-sent unchanged
    assert run.text_budget == TEXT_BUDGET_CHARS // 2
    assert "INCOMPLETE TEXT" not in llm.prompts[2] and "INCOMPLETE TEXT" in llm.prompts[3]
    assert run.findings.provisions[0].text_complete is False


def test_second_413_fails_instead_of_looping(s74_plan):
    with pytest.raises(Exception) as raised:
        run_researcher(s74_plan, [tool_call("74"), report(), TOO_LARGE, TOO_LARGE], mock_client())
    assert is_request_too_large(raised.value)


def test_other_errors_are_not_retried(s74_plan):
    llm_error = RuntimeError("Error code: 500 - internal error")
    with pytest.raises(Exception, match="internal error"):
        run_researcher(s74_plan, [tool_call("74"), report(), llm_error, final(findings_dict())], mock_client())
