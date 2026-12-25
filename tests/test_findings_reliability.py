"""Phase 7 reliability fixes, offline (answers by passage id since Phase 9): bounded Task 2 retries, code-derived
provenance, the discovered-candidate relevance filter and findings diagnostics.

Same set-up as test_flow_discovery.py: real CrewAI agents, tasks, tool and
guardrail; a ScriptedLLM; India Code served from real recorded responses.
"""

import json

import pytest

from src.agents.legal_researcher import MAX_RETRIEVALS, create_legal_researcher
from src.flows.legal_research_flow import LegalResearchFlowError
from src.guardrails.research_findings import attach_provenance, find_evidence_problems, lookup_key
from src.schemas.discovery import ProvisionCandidate
from src.schemas.research_findings import ResearcherAnswer, ResearchFindingsDraft
from src.tasks import legal_research as lr
from src.tasks.legal_research import (
    FEEDBACK_LIMIT_CHARS,
    MAX_ANSWERS,
    PROMPT_TOKEN_LIMIT,
    TEXT_BUDGET_CHARS,
    FindingsRejectedError,
    build_retrieved_material,
    missing_leads,
    create_findings_task,
    estimate_request_tokens,
    format_corrections,
    run_legal_research,
)
from src.tasks.provision_discovery import assess_candidate, discover_for_plan
from src.tasks.retrieval_queue import build_retrieval_queue
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_flow_discovery import (
    ICA,
    RERA,
    RERA_IC,
    RERA_ID,
    S18_EXCERPT,
    S18_URL,
    india_code,
    lead,
    make_flow,
    offline_discover,
    offline_fetch,
    provision,
    rera_findings,
    rera_plan,  # noqa: F401  (pytest fixture)
    sections,
    with_leads,
)
from tests.helpers import scripted_answer
from tests.test_legal_researcher import S74_URL, ScriptedLLM, recorded

UNIQUE_STATEMENT = "ZZ-UNIQUE-REJECTED-STATEMENT-" + "x" * 400  # marks the rejected answer


answer = scripted_answer


def bad_quote_findings() -> dict:
    data = rera_findings()
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = (
        "the promoter shall refund the whole amount ... with interest at twelve per cent"
    )
    data["question_results"][0]["findings"][0]["statement"] = UNIQUE_STATEMENT
    return data


def run_research(plan, replies, discovery=None, diagnostics=None):
    llm = ScriptedLLM(replies)
    tool = StatuteRetrievalTool(http_client=india_code())
    agent = create_legal_researcher(llm=llm)
    if discovery is None:
        discovery = discover_for_plan(plan, offline_discover())
    run = run_legal_research(agent, plan, discovery=discovery, diagnostics=diagnostics,
                             tool=tool)
    return run, llm


# --- 1-3. Retry and token management --------------------------------------------------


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
    flow, llm, tool = make_flow(replies)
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


# --- 4-5. Deterministic provenance ------------------------------------------------------


def test_provenance_is_set_by_code(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    data = rera_findings()
    data["provisions"].append(provision(RERA, "none given", True, None, None, status="not_attempted"))
    draft = ResearchFindingsDraft.model_validate(data)
    findings = attach_provenance(draft, rera_plan, discovery.provisions)
    by_section = {p.section: p for p in findings.provisions}
    assert (by_section["74"].origin, by_section["74"].from_plan) == ("user_explicit", True)
    assert (by_section["18"].origin, by_section["18"].from_plan, by_section["18"].discovery_rank) == (
        "india_code_discovery", False, 3)
    assert (by_section["none given"].origin, by_section["none given"].from_plan) == ("plan_lead", True)
    assert by_section["19"].origin == "india_code_discovery" and by_section["19"].from_plan is False


def test_model_cannot_supply_provenance(rera_plan):
    """The schema sent to Groq has no provenance fields, and any the model adds are ignored."""
    schema = json.dumps(ResearchFindingsDraft.model_json_schema())
    assert '"from_plan"' not in schema and '"origin"' not in schema and '"discovery_rank"' not in schema
    lying = rera_findings(s18_from_plan=True)  # claims the discovered s.18 was a plan lead
    for p in lying["provisions"]:
        p["origin"] = "plan_lead"
    draft = ResearchFindingsDraft.model_validate(lying)
    findings = attach_provenance(draft, rera_plan, discover_for_plan(rera_plan, offline_discover()).provisions)
    s18 = next(p for p in findings.provisions if p.section == "18")
    assert (s18.from_plan, s18.origin) == (False, "india_code_discovery")


def test_flow_findings_carry_code_provenance_despite_the_model(rera_plan):
    replies = [rera_plan, answer(rera_findings(s18_from_plan=True))]
    flow, llm, tool = make_flow(replies)
    flow.kickoff(inputs={"query": rera_plan.original_query})
    s18 = next(p for p in flow.state.findings.provisions if p.section == "18")
    s74 = next(p for p in flow.state.findings.provisions if p.section == "74")
    assert (s18.from_plan, s18.origin, s18.source_url) == (False, "india_code_discovery", S18_URL)
    assert (s74.from_plan, s74.origin, s74.source_url) == (True, "user_explicit", S74_URL)
    assert "from_plan" not in llm.prompts[-1]


# --- 6-8. Relevance filter --------------------------------------------------------------


def candidate(section="5", rank=2, matched=(), title_match=False):
    return ProvisionCandidate(
        act_name=RERA_IC, act_id=RERA_ID, section_number=section, section_title="Some title.", rank=rank,
        matched_terms=list(matched), title_match=title_match, snippet="text",
        source_url="https://indiacode.gov.in/server/api/core/items/0b000f69-17c4-465e-a7e0-cad878af1f02",
    )


EIGHT = ["refund", "possession", "delay", "compensation", "interest", "amount", "paid", "developer"]


def test_relevant_rera_candidates_survive(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    decisions = discovery.leads[0].decisions
    assert "18" in sections(discovery)
    assert all(d.retained for d in decisions) and all(d.reason for d in decisions)


@pytest.mark.parametrize("cand,keep", [
    (candidate(matched=["right"]), False),                                   # 1 of 8, rank 2 (live CPA s.18)
    (candidate(rank=3, matched=["possession", "refund"]), False),           # 2 of 8, rank 3 (live CPA s.19)
    (candidate(matched=["possession", "delay", "interest", "amount"]), True),  # half of the terms
    (candidate(matched=["interest"], title_match=True), True),               # a term in the title
    (candidate(rank=1, matched=["delay"]), True),                            # India Code's top result
    (candidate(rank=1, matched=[]), False),                                  # top result, no local match
])
def test_relevance_rules(cand, keep):
    decision = assess_candidate(cand, EIGHT)
    assert decision.retained is keep
    assert f"India Code rank {cand.rank}" in decision.reason


def test_bar_scales_with_the_number_of_terms():
    """Not a fixed count: 1 matched term is enough for 2 terms, 3 are not enough for 8."""
    assert assess_candidate(candidate(matched=["refund"]), ["refund", "interest"]).retained
    assert not assess_candidate(candidate(matched=["refund", "delay", "paid"]), EIGHT).retained


def _weakened(status_terms):
    """A discover() whose RERA candidates match only `status_terms` (real records otherwise)."""
    def discover(request):
        result = offline_discover()(request)
        weak = [c.model_copy(update={"matched_terms": status_terms, "title_match": False, "rank": c.rank + 1})
                for c in result.candidates]
        return result.model_copy(update={"candidates": weak})
    return discover


def test_weak_candidates_are_held_back_with_reasons(rera_plan):
    discovery = discover_for_plan(rera_plan, _weakened(["possession"]))
    lead_outcome = discovery.leads[0]
    assert discovery.provisions == [] and lead_outcome.selected_sections == []
    assert lead_outcome.result.candidates  # still on record
    assert all(not d.retained and d.reason.startswith("weak match") for d in lead_outcome.decisions)
    material, _ = build_retrieved_material(rera_plan, [offline_fetch(ICA, "74")], discovery=discovery)
    assert material.endswith(f"- {RERA}")  # Task 2 is told it was not retrieved
    [missing] = missing_leads(rera_plan, {lookup_key(ICA, "74")}, discovery)
    assert "only weak candidates, not looked up" in missing.reason  # the report says why


def test_filtering_frees_lookups_and_respects_the_budget(rera_plan):
    """Weak candidates for one Act do not use lookups; another Act-only lead gets them."""
    explicit = [lead(ICA, str(n), reason="x") for n in (70, 71, 72)]
    plan = with_leads(rera_plan, [lead(), *explicit])
    weak = discover_for_plan(plan, _weakened(["possession"]))
    assert weak.provisions == [] and weak.explicit_lookups == 3
    for n_explicit in range(0, MAX_RETRIEVALS + 1):
        p = with_leads(rera_plan, [lead(), *[lead(ICA, str(60 + i), reason="x") for i in range(n_explicit)]])
        d = discover_for_plan(p, offline_discover())
        assert len(build_retrieval_queue(p, d).lookups) <= MAX_RETRIEVALS


def test_duplicates_are_recorded_as_decisions(rera_plan):
    plan = with_leads(rera_plan, [lead(), lead(RERA, "18")])
    discovery = discover_for_plan(plan, offline_discover())
    s18 = next(d for d in discovery.leads[0].decisions if d.section_number == "18")
    assert not s18.retained and s18.reason.startswith("duplicate")


# --- 9. Diagnostics ---------------------------------------------------------------------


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
    flow, llm, tool = make_flow(replies)
    flow.kickoff(inputs={"query": rera_plan.original_query})
    findings_json = flow.state.findings.model_dump_json()
    assert UNIQUE_STATEMENT not in findings_json and "rejected" not in findings_json
    diagnostics_json = json.dumps([a.model_dump() for a in flow.state.findings_diagnostics])
    assert UNIQUE_STATEMENT in diagnostics_json
    for secret_marker in ("gsk_", "api_key", "Authorization", "GROQ"):
        assert secret_marker not in diagnostics_json


# --- 10. Quote and evidence checks remain strict ------------------------------------------


@pytest.mark.parametrize("excerpt", [
    "to return the amount received by him ... with interest at such rate",            # ellipsis
    "to return the amount received by him in respect of that apartment with interest",  # joined passages
    "to return the money received by him in respect of that apartment, plot, building",  # one word changed
    "return the amount",                                                                # too short
])
def test_quote_checks_are_unchanged(rera_plan, excerpt):
    discovery = discover_for_plan(rera_plan, offline_discover())
    data = rera_findings()
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = excerpt
    problems = find_evidence_problems(ResearchFindingsDraft.model_validate(data), rera_plan,
                                      recorded(data, offline_fetch), discovery.provisions)
    assert any("supporting_excerpt" in p for p in problems)


def test_the_retry_is_checked_as_strictly_as_the_first(rera_plan):
    with pytest.raises(FindingsRejectedError):
        run_research(rera_plan, [answer(bad_quote_findings()), answer(bad_quote_findings()), answer(rera_findings())])


def test_findings_task_still_has_the_evidence_guardrail(rera_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    task = create_findings_task(agent, rera_plan, [offline_fetch(ICA, "74")])
    assert task.guardrail is not None and task.guardrail_max_retries == 0
    assert estimate_request_tokens(task, agent) <= PROMPT_TOKEN_LIMIT
