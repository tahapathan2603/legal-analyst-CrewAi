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
from src.config.llm_errors import LLMStopped
from src.guardrails.research_findings import find_evidence_problems, lookup_key
from src.schemas.research_findings import QuestionResult, ResearcherAnswer, ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.retrieval_queue import build_retrieval_queue
from src.tasks.legal_research import (
    CHARS_PER_TOKEN,
    PROMPT_TOKEN_LIMIT,
    TEXT_BUDGET_CHARS,
    allocate_text_budget,
    build_retrieved_material,
    create_findings_task,
    cut_text,
)
from tests.test_legal_researcher import (
    ICA,
    ScriptedLLM,
    final,
    findings_dict,
    provision,
    recorded,
    run_researcher,
    s74_plan,  # noqa: F401  (pytest fixture)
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
        create_findings_task(agent, plan, results, text_budget=text_budget).execute_sync()
    prompt = "".join(m["content"] for m in llm.messages)
    schema = json.dumps(to_strict_json_schema(ResearcherAnswer))  # the response_format sent
    return prompt, len(prompt) + len(schema)


def block_for(material: str, act: str, section: str) -> str:
    """One provision's block: from its header to the next section or list."""
    return next(b for b in material.split("\n\n") if re.match(rf"(RETRIEVED TEXT:\n)?SECTION \d+: {re.escape(act)}, s\. {section} ", b))


# --- A. Reduced Task 2 context --------------------------------------------------------

def test_task2_prompt_contains_only_what_it_needs(pune_plan, live_results):
    prompt, _ = task2_request(pune_plan, live_results)
    for q in pune_plan.research_questions:
        assert q.question in prompt
    assert pune_plan.original_query in prompt and "[E1] " in prompt
    assert live_results[0].source_url not in prompt  # URLs, footnotes and records are added to the report by code
    assert not any(f in prompt for r in live_results for f in r.footnotes)
    # Not needed by Task 2, so no longer sent:
    assert "Format your final answer according to the following OpenAPI schema" not in prompt
    assert "JURISDICTION:" not in prompt
    assert pune_plan.provision_leads[0].reason not in prompt  # lead reasons
    assert "confidence" not in prompt


def test_task2_request_for_the_failed_live_case_fits_groq(pune_plan, live_results):
    """Prompt plus answer must stay under 8,000 tokens: the prompt may take 4,500."""
    _, size = task2_request(pune_plan, live_results)
    assert size / CHARS_PER_TOKEN < PROMPT_TOKEN_LIMIT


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


def test_truncated_text_is_labelled(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results, 6000)
    s73 = block_for(material, ICA, "73")
    assert "PARTLY SHOWN; not shown: Illustrations" in s73 and "[not shown: Illustrations" in s73
    assert shown_complete[lookup_key(ICA, "73")] is False


def test_complete_text_is_labelled_whole(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results)
    s5 = block_for(material, "Limitation Act, 1963", "5")
    assert "| shown whole" in s5 and "not shown" not in s5
    assert live_results[3].text.strip()[-60:] in s5     # the whole text, to the end
    assert shown_complete[lookup_key("Limitation Act, 1963", "5")] is True


def test_guardrail_checks_text_complete(s74_plan):
    data = findings_dict(provisions=[provision(text_complete=True)])
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, recorded(data, complete=False))
    assert any("text_complete must be false" in p for p in problems)

    data = findings_dict(provisions=[provision(text_complete=False)])
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, recorded(data, complete=True))
    assert any("text_complete must be true" in p for p in problems)


# --- C. Act-only leads and invented section numbers ----------------------------------

def test_act_only_leads_are_never_queued_for_lookup(pune_plan):
    """Without discovery, code looks up only leads that name a section."""
    queue = build_retrieval_queue(pune_plan)
    assert [(l.act_name, l.section) for l in queue.lookups] == [
        (ICA, "73"), ("Limitation Act, 1963", "5"), (ICA, "74")  # suggestions: one per Act first
    ]


def test_act_only_leads_are_listed_as_not_retrieved(pune_plan, live_results):
    material, _ = build_retrieved_material(pune_plan, live_results)
    not_retrieved = material.split("NOT RETRIEVED")[1].split("\n")
    assert f"- {RERA}" in not_retrieved and f"- {CPA}" in not_retrieved


def test_lookups_with_invented_sections_are_left_out(pune_plan, live_results):
    material, shown_complete = build_retrieved_material(pune_plan, live_results)
    assert f"{RERA}, s. 18" not in material and f"{CPA}, s. 14" not in material
    assert lookup_key(RERA, "18") not in shown_complete


def test_guardrail_rejects_reporting_an_invented_section(s74_plan):
    data = findings_dict()
    data["provisions"].append({**provision(), "act_name": RERA, "section": "18", "from_plan": False})
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, recorded(data))
    assert any("only plan leads that give both an Act and a section" in p for p in problems)


def test_act_name_matching_ignores_india_code_formatting():
    assert lookup_key("The Real Estate (Regulation and Development) Act, 2016.", "18") == lookup_key(RERA, "18")


# --- D. Explanations for partially answered questions --------------------------------

def test_status_rules_are_stated_up_front(pune_plan, live_results):
    prompt, _ = task2_request(pune_plan, live_results)
    assert "partially_answered (findings and a gap)" in prompt
    description = QuestionResult.model_fields["unanswered_reason"].description
    assert description.startswith("REQUIRED when status is partially_answered or unanswered")


def test_partially_answered_without_reason_is_still_rejected(s74_plan):
    data = findings_dict(q1_status="partially_answered")
    data["question_results"][0]["unanswered_reason"] = None
    problems = find_evidence_problems(ResearchFindings.model_validate(data), s74_plan, recorded(data))
    assert any("Q1 is 'partially_answered': unanswered_reason is required" in p for p in problems)


# --- E. Oversized requests (HTTP 413) -------------------------------------------------

class RequestTooLarge(Exception):
    """Shaped like Groq's 413 as the OpenAI client raises it."""

    status_code = 413


TOO_LARGE = RequestTooLarge("Error code: 413 - Request too large for model `openai/gpt-oss-120b`")


def test_researcher_does_not_resend_identical_requests():
    assert create_legal_researcher(llm=ScriptedLLM([])).max_retry_limit == 0


def test_repeated_413s_stop_with_the_evidence_kept(s74_plan, waits):
    with pytest.raises(LLMStopped) as raised:
        run_researcher(s74_plan, [TOO_LARGE] * 9, mock_client())
    assert raised.value.failure.kind == "request_too_large"
    assert len(raised.value.calls) == 3 and waits == [5.0, 15.0]


def test_errors_retrying_cannot_fix_are_not_retried(s74_plan, waits):
    with pytest.raises(LLMStopped, match="bad request") as raised:
        run_researcher(s74_plan, [RuntimeError("Error code: 400 - bad request"), final(findings_dict())], mock_client())
    assert len(raised.value.calls) == 1 and waits == []


