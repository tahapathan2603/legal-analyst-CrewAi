"""Deterministic statute retrieval (src/tasks/retrieval_queue.py), offline.

Code, not the Legal Researcher, decides what is looked up:
  sections the user named first, then candidates (discovered on India Code, or
  suggested by the analyst) shared between the Acts, deduplicated, capped at five, run through the existing
  StatuteRetrievalTool. The researcher only analyses the results.

India Code is the mock from test_flow_discovery.py (real recorded responses).
The main plan has an Act-only RERA lead (the user's) and an explicit Indian
Contract Act s.73 lead (named in the query), as in the Phase 7 live run where the
model skipped s.73.
"""

import pytest

from src.agents.legal_researcher import create_legal_researcher
from src.flows import legal_research_flow as flow_module
from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError
from src.guardrails.research_findings import attach_provenance, find_evidence_problems, lookup_key
from src.schemas.discovery import DiscoveredProvision, PlanDiscovery, ProvisionCandidate
from src.schemas.research_findings import ResearchFindingsDraft
from src.schemas.research_plan import KeyFacts, ResearchPlan
from src.schemas.retrieval import QueuedLookup, RetrievalQueue
from src.tasks.legal_research import build_retrieved_material, missing_leads, performed_lookups, recorded_evidence, run_legal_research
from src.tasks.provision_discovery import discover_for_plan
from src.tasks.retrieval_queue import MAX_RETRIEVALS, build_retrieval_queue, execute_retrieval, retrieve_for_plan
from src.tasks.section_check import check_section
from src.tools.india_code import retrieve_statute
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_flow_discovery import (
    ICA,
    ICA_S73,
    RERA,
    RERA_IC,
    RERA_ID,
    S18_EXCERPT,
    S18_URL,
    S19_URL,
    S73_URL,
    answer,
    honest_findings,
    india_code,
    lead,
    offline_discover,
    rera_plan,  # noqa: F401  (pytest fixture)
    with_leads,
)
from tests.test_legal_research_flow import FlowLLM
from tests.test_legal_researcher import ScriptedLLM

S73_EXCERPT = (
    "the party who suffers by such breach is entitled to receive, from the party who has broken "
    "the contract, compensation for any loss or damage caused to him thereby"
)


@pytest.fixture
def ica73_plan(rera_plan):
    """Act-only RERA lead (listed first) plus ICA s.73, named by the user."""
    return with_leads(rera_plan, [lead(), lead(ICA, "73", reason="Damages for breach of the sale agreement.")])


def tool(**mock) -> StatuteRetrievalTool:
    return StatuteRetrievalTool(http_client=india_code(**mock))


def discovery_for(plan):
    return discover_for_plan(plan, offline_discover())


def order(run) -> list[tuple]:
    return [(o.lookup.position, o.lookup.act_name, o.lookup.section, o.lookup.origin) for o in run.outcomes]


def analysed_findings(plan, run) -> dict:
    """Honest findings for `run`, with Q1 answered from s.73 and s.18."""
    data = honest_findings(plan, run, discovery_for(plan))
    data["question_results"][0] = {**data["question_results"][0], "status": "partially_answered", "findings": [
        {"statement": "Damages for breach cover loss arising naturally from it.", "act_name": ICA,
         "section": "73", "supporting_excerpt": S73_EXCERPT},
        {"statement": "On delay the promoter must return the amount with interest.", "act_name": RERA_IC,
         "section": "18", "supporting_excerpt": S18_EXCERPT}],
        "unanswered_reason": "The prescribed interest rate is set by rules, which were not retrieved."}
    return data


def without(data: dict, section: str) -> dict:
    """The same findings with one provision (and any finding citing it) left out."""
    out = {**data, "provisions": [p for p in data["provisions"] if p["section"] != section]}
    out["question_results"] = [{**q, "findings": [f for f in q["findings"] if f["section"] != section]}
                               for q in data["question_results"]]
    return out


def with_quotes(data: dict, quote: str) -> dict:
    """The same findings, every one resting on `quote`."""
    return {**data, "question_results": [{**q, "findings": [{**f, "supporting_excerpt": quote} for f in q["findings"]]}
                                         for q in data["question_results"]]}


def problems_in(findings, plan, run) -> list[str]:
    """The evidence check, against exactly what `run` recorded and Task 2 was shown."""
    discovery = discovery_for(plan)
    return find_evidence_problems(findings, plan, recorded_evidence(plan, run.results, discovery=discovery, retrieval=run),
                                  discovery.provisions)


def flow_for(replies, **mock):
    llm = FlowLLM(replies)
    statute_tool = tool(**mock)
    flow = LegalResearchFlow(llm=llm, statute_tool=statute_tool, discover=offline_discover(),
                             suppress_flow_events=True)
    return flow, llm, statute_tool


# --- The test fixture for s.73 -----------------------------------------------------------


def test_offline_s73_is_the_recorded_live_result():
    """The mocked s.73 response reproduces the Phase 6 live result exactly."""
    result = retrieve_statute(ICA, "73", client=india_code())
    assert result.retrieval_status == "retrieved"
    assert (result.text, result.source_url, result.section_title, result.act_id) == (
        ICA_S73["text"], S73_URL, ICA_S73["section_title"], ICA_S73["act_id"])


# --- 1-2. Order: explicit leads, then discovered candidates ---------------------------------


def test_explicit_ica_73_is_retrieved_before_discovered_candidates(ica73_plan):
    statute_tool = tool()
    run = retrieve_for_plan(ica73_plan, statute_tool, discovery_for(ica73_plan))
    assert order(run) == [
        (1, ICA, "73", "user_explicit"),
        (2, RERA_IC, "19", "india_code_discovery"),
        (3, RERA_IC, "18", "india_code_discovery"),
    ]
    assert [r.requested_section for r in statute_tool.results] == ["73", "19", "18"]  # actual call order
    assert all(r.retrieval_status == "retrieved" for r in run.results)


def test_discovered_rera_18_is_retrieved_afterwards_with_its_provenance(ica73_plan):
    run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    s18 = next(o for o in run.outcomes if o.lookup.section == "18")
    assert s18.lookup.position > 1
    assert (s18.lookup.lead_act, s18.lookup.act_id, s18.lookup.discovery_rank) == (RERA, RERA_ID, 3)
    assert (s18.result.retrieval_status, s18.result.source_url, s18.result.act_id) == ("retrieved", S18_URL, RERA_ID)
    assert s18.result.verification_status == "unverified"


def test_user_named_first_then_suggestions_by_confidence(rera_plan):
    low = {**lead(ICA, "75", "analyst_suggestion", "x"), "confidence": "low"}
    plan = with_leads(rera_plan, [low, lead(ICA, "74", "analyst_suggestion", "x"), lead(ICA, "73")])
    queue = build_retrieval_queue(plan)
    assert [(l.section, l.origin) for l in queue.lookups] == [
        ("73", "user_explicit"), ("74", "analyst_suggestion"), ("75", "analyst_suggestion")]


def test_without_discovery_act_only_leads_are_not_looked_up(ica73_plan):
    statute_tool = tool()
    run = retrieve_for_plan(ica73_plan, statute_tool, None)
    assert order(run) == [(1, ICA, "73", "user_explicit")]
    assert run.queue.skipped == []  # an Act-only lead is not a lookup; Task 2 lists it as not looked up


# --- 3. Duplicates ---------------------------------------------------------------------------


def test_duplicate_plan_leads_are_retrieved_once(rera_plan):
    plan = with_leads(rera_plan, [lead(ICA, "73"), lead(ICA, "73(1)", reason="x"),
                                  lead("Indian Contract Act 1872", "73", reason="x")])
    statute_tool = tool()
    run = retrieve_for_plan(plan, statute_tool)
    assert [r.requested_section for r in statute_tool.results] == ["73"]
    assert [(s.section, s.reason) for s in run.queue.skipped] == [
        ("73(1)", "duplicate of lookup 1"), ("73", "duplicate of lookup 1")]


def test_discovered_copy_of_an_explicit_lead_is_retrieved_once(rera_plan):
    discovery = discovery_for(rera_plan)  # finds RERA s.19 and s.18
    plan = with_leads(rera_plan, [lead(), lead(RERA, "18")])
    queue = build_retrieval_queue(plan, discovery)
    assert [(l.act_name, l.section, l.origin) for l in queue.lookups] == [
        (RERA, "18", "user_explicit"), (RERA_IC, "19", "india_code_discovery")]
    assert [(s.section, s.origin, s.reason) for s in queue.skipped] == [
        ("18", "india_code_discovery", "duplicate of lookup 1")]


def test_same_india_code_section_under_another_name_is_queued_once(rera_plan):
    """Deduplicated by India Code act_id too, not only by the Act's name."""
    discovery = discovery_for(rera_plan)
    s18 = next(p for p in discovery.provisions if p.candidate.section_number == "18")
    twin = s18.model_copy(update={"lead_act": "Housing Regulation Act", "candidate": s18.candidate.model_copy(
        update={"act_name": "Real Estate Act"})})
    queue = build_retrieval_queue(rera_plan, discovery.model_copy(update={"provisions": [s18, twin]}))
    assert [l.section for l in queue.lookups] == ["74", "18"]
    assert [(s.act_name, s.reason) for s in queue.skipped] == [("Real Estate Act", "duplicate of lookup 2")]


def test_one_section_reached_by_two_act_names_is_reported_once(rera_plan):
    """Names code cannot match up front are both looked up, then recognised as the
    same India Code section (act_id + section): kept once, reportable under either name."""
    plan = with_leads(rera_plan, [lead(ICA, "74"), lead("The Indian Contract Act", "74", reason="x")])
    run = retrieve_for_plan(plan, tool())
    assert [o.duplicate_of for o in run.outcomes] == [None, 1]
    assert len(run.results) == 1 and run.lookups_made == 2
    assert performed_lookups(run) == [{lookup_key(ICA, "74"), lookup_key("The Indian Contract Act", "74")}]


# --- 4. Five-lookup limit -----------------------------------------------------------------------


def test_five_lookup_limit_is_enforced(rera_plan):
    explicit = [lead(ICA, str(n), reason="x") for n in range(70, 77)]  # seven
    plan = with_leads(rera_plan, [lead(), *explicit])
    statute_tool = tool()
    run = retrieve_for_plan(plan, statute_tool, discovery_for(rera_plan))  # two more discovered sections
    assert [l.section for l in run.queue.lookups] == ["70", "71", "72", "73", "74"]
    assert len(statute_tool.results) == run.lookups_made == MAX_RETRIEVALS
    assert [(s.section, s.reason) for s in run.queue.skipped] == [
        ("75", "over the 5-lookup limit"), ("76", "over the 5-lookup limit"),
        ("19", "over the 5-lookup limit"), ("18", "over the 5-lookup limit")]


def test_tool_usage_limit_backs_up_the_queue(ica73_plan):
    """Even a queue built by hand past its limit cannot make more lookups than allowed."""
    lookups = [QueuedLookup(position=n, act_name=ICA, section=s, origin="user_explicit")
               for n, s in enumerate(("73", "74", "75"), start=1)]
    statute_tool = tool()
    run = execute_retrieval(RetrievalQueue(lookups=lookups, skipped=[], max_lookups=2), statute_tool)
    assert len(statute_tool.results) == 2
    assert run.outcomes[2].result is None and run.outcomes[2].error


# --- 5. Failed retrievals -------------------------------------------------------------------------


def test_failed_lookup_is_recorded_and_later_lookups_still_run(ica73_plan):
    run = retrieve_for_plan(ica73_plan, tool(fail={"19"}), discovery_for(ica73_plan))
    statuses = [(o.lookup.section, o.result.retrieval_status) for o in run.outcomes]
    assert statuses == [("73", "retrieved"), ("19", "source_unavailable"), ("18", "retrieved")]
    material, _ = build_retrieved_material(ica73_plan, run.results, discovery=discovery_for(ica73_plan), retrieval=run)
    assert f"- {RERA_IC}, s. 19: source_unavailable" in material.split("NOT RETRIEVED")[1]


def test_crashing_lookup_is_recorded_and_later_lookups_still_run(ica73_plan):
    class Flaky(StatuteRetrievalTool):
        def _run(self, act_name, section):
            if section == "19":
                raise RuntimeError("connection reset")
            return super()._run(act_name, section)

    discovery = discovery_for(ica73_plan)
    run = retrieve_for_plan(ica73_plan, Flaky(http_client=india_code()), discovery)
    s19 = next(o for o in run.outcomes if o.lookup.section == "19")
    assert s19.result is None and "connection reset" in s19.error
    assert [r.requested_section for r in run.results] == ["73", "18"]
    material, _ = build_retrieved_material(ica73_plan, run.results, discovery=discovery, retrieval=run)
    assert f"- {RERA_IC}, s. 19" in material.split("NOT RETRIEVED")[1]
    missing = missing_leads(ica73_plan, {lookup_key(ICA, "73"), lookup_key(RERA_IC, "18")}, discovery, run)
    assert any(m.section == "19" and "the lookup failed:" in m.reason for m in missing)


# --- 6-7. Real results reach Task 2, with provenance --------------------------------------------


def test_flow_hands_the_real_retrieved_text_to_task_2(ica73_plan):
    expected = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    flow, llm, statute_tool = flow_for([ica73_plan, answer(analysed_findings(ica73_plan, expected))])
    flow.kickoff(inputs={"query": ica73_plan.original_query})

    state = flow.state
    assert state.status == "completed"
    assert [c["task"] for c in llm.calls] == ["legal_query_analysis", "legal_findings"]  # no retrieval task
    assert order(state.retrieval) == order(expected) and state.statute_lookups == 3
    prompt = llm.prompts[-1]
    assert ICA_S73["text"][:300] in prompt                       # the actual s.73 text
    assert "he shall be liable on demand to the allottees" in prompt  # the actual s.18 text
    assert {p.source_url for p in state.findings.provisions if p.source_url} == {S73_URL, S19_URL, S18_URL}


def test_flow_findings_carry_code_provenance(ica73_plan):
    expected = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    flow, llm, statute_tool = flow_for([ica73_plan, answer(analysed_findings(ica73_plan, expected))])
    findings = flow.kickoff(inputs={"query": ica73_plan.original_query})
    by_section = {p.section: p for p in findings.provisions}
    assert (by_section["73"].origin, by_section["73"].from_plan, by_section["73"].source_url) == (
        "user_explicit", True, S73_URL)
    assert (by_section["18"].origin, by_section["18"].from_plan, by_section["18"].discovery_rank,
            by_section["18"].source_url) == ("india_code_discovery", False, 3, S18_URL)
    assert (by_section["19"].origin, by_section["19"].discovery_rank) == ("india_code_discovery", 1)
    assert all(p.verification_status == "unverified" for p in findings.provisions)


def test_flow_reports_a_failed_lookup_and_keeps_the_rest(ica73_plan):
    expected = retrieve_for_plan(ica73_plan, tool(fail={"19"}), discovery_for(ica73_plan))
    flow, llm, statute_tool = flow_for([ica73_plan, answer(analysed_findings(ica73_plan, expected))], fail={"19"})
    findings = flow.kickoff(inputs={"query": ica73_plan.original_query})
    statuses = {p.section: p.retrieval_status for p in findings.provisions}
    assert statuses == {"73": "retrieved", "19": "source_unavailable", "18": "retrieved"}


def test_retrieval_failure_stops_the_flow_before_the_researcher(ica73_plan, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("queue bug")
    monkeypatch.setattr(flow_module, "retrieve_for_plan", broken)
    flow, llm, statute_tool = flow_for([ica73_plan])
    with pytest.raises(LegalResearchFlowError, match="queue bug"):
        flow.kickoff(inputs={"query": ica73_plan.original_query})
    assert (flow.state.status, flow.state.failed_step) == ("failed", "retrieve_provisions")
    assert [c["task"] for c in llm.calls] == ["legal_query_analysis"]


# --- 10. The researcher cannot silently skip an explicit provision ----------------------------------


def test_findings_that_leave_out_retrieved_s73_are_rejected(ica73_plan):
    run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    skipped = ResearchFindingsDraft.model_validate(without(analysed_findings(ica73_plan, run), "73"))
    problems = problems_in(skipped, ica73_plan, run)
    assert any("A provision that was looked up is missing from provisions (indian contract act 1872, s. 73)" in p
               for p in problems)


def test_findings_cannot_claim_a_lookup_that_was_not_made(ica73_plan):
    run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan), max_lookups=1)  # only s.73
    data = analysed_findings(ica73_plan, retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan)))
    problems = problems_in(ResearchFindingsDraft.model_validate(data), ica73_plan, run)
    assert any("s. 18: this provision was not looked up in this run" in p for p in problems)


def test_s73_is_reported_even_if_the_researcher_ignores_it(ica73_plan):
    """The list of provisions no longer depends on the model at all."""
    expected = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    flow, llm, statute_tool = flow_for([ica73_plan, answer(without(analysed_findings(ica73_plan, expected), "73"))])
    findings = flow.kickoff(inputs={"query": ica73_plan.original_query})
    s73 = next(p for p in findings.provisions if p.section == "73")
    assert (s73.retrieval_status, s73.source_url) == ("retrieved", S73_URL)


# --- 11. The guardrail checks the recorded results, without network requests ------------------------


@pytest.fixture
def no_network(monkeypatch):
    """Every httpx request, by any client, is counted and refused."""
    requests = []

    def refuse(self, request, **kwargs):
        requests.append(str(request.url))
        raise AssertionError(f"unexpected network request: {request.url}")
    monkeypatch.setattr("httpx.Client.send", refuse)
    return requests


def test_guardrail_uses_recorded_results_without_network_requests(ica73_plan, request):
    """Rejection, retry and acceptance all run on the recorded retrieval."""
    discovery = discovery_for(ica73_plan)
    run = retrieve_for_plan(ica73_plan, tool(), discovery)
    good = analysed_findings(ica73_plan, run)
    bad = with_quotes(good, "Words that no section contains, whatever the model says.")
    requests = request.getfixturevalue("no_network")  # from here on, nothing may be fetched
    agent = create_legal_researcher(llm=ScriptedLLM([answer(bad), answer(good)]))
    result = run_legal_research(agent, ica73_plan, discovery=discovery, retrieval=run)
    assert [a.outcome for a in result.diagnostics] == ["rejected", "accepted"]
    assert requests == []


def test_flow_requests_each_provision_from_india_code_once(ica73_plan):
    expected = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    good = analysed_findings(ica73_plan, expected)
    log = []
    flow, llm, statute_tool = flow_for([ica73_plan, answer(with_quotes(good, "Words that no section contains.")), answer(good)], log=log)
    flow.kickoff(inputs={"query": ica73_plan.original_query})
    lookups = [q.rsplit(":", 1)[1] for q in log if "section_number:" in q]
    assert lookups == ["73", "19", "18"]  # the rejected attempt and the retry added none


def test_recorded_result_is_the_truth_even_if_india_code_differs_now(ica73_plan):
    """A lookup that failed in this run stays failed: s.19 is available on the mock
    India Code, but claiming it was retrieved is rejected."""
    run = retrieve_for_plan(ica73_plan, tool(fail={"19"}), discovery_for(ica73_plan))
    honest = analysed_findings(ica73_plan, run)
    assert problems_in(ResearchFindingsDraft.model_validate(honest), ica73_plan, run) == []
    full_run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    claims_s19 = analysed_findings(ica73_plan, full_run)
    problems = problems_in(ResearchFindingsDraft.model_validate(claims_s19), ica73_plan, run)
    assert any("s. 19: you reported retrieval_status 'retrieved', but the tool returns 'source_unavailable'" in p
               for p in problems)


def test_quote_from_text_that_was_not_shown_is_rejected(ica73_plan):
    """s.73 is cut in Task 2. A true quote from the unseen part is not evidence the
    researcher had, so it is rejected; one from the shown part passes."""
    run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    data = analysed_findings(ica73_plan, run)
    assert problems_in(ResearchFindingsDraft.model_validate(data), ica73_plan, run) == []
    unseen = ICA_S73["text"].strip()[-80:]
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = unseen
    problems = problems_in(ResearchFindingsDraft.model_validate(data), ica73_plan, run)
    assert len(problems) == 1 and "does not appear in the retrieved text" in problems[0]


def test_discovered_section_may_be_reported_under_the_plan_s_act_name(ica73_plan):
    run = retrieve_for_plan(ica73_plan, tool(), discovery_for(ica73_plan))
    evidence = recorded_evidence(ica73_plan, run.results, discovery=discovery_for(ica73_plan), retrieval=run)
    assert [e.result.requested_section for e in evidence] == ["73", "19", "18"]
    assert lookup_key(RERA, "18") in evidence[2].names and evidence[2].text_complete


# --- 12. Discovered lookups are shared between Acts --------------------------------------------------


def discovered(act: str, *numbers: str):
    """Discovered sections of a made-up Act (queue tests only; nothing is fetched)."""
    return [DiscoveredProvision(lead_act=act, candidate=ProvisionCandidate(
        act_name=act, act_id=f"ID_{act.replace(' ', '_')}", section_number=n, section_title="t", rank=rank,
        matched_terms=[], title_match=False, snippet="text", source_url=S18_URL))
        for rank, n in enumerate(numbers, start=1)]


def queue_for(plan, provisions, **kwargs):
    return build_retrieval_queue(
        plan, PlanDiscovery(leads=[], provisions=provisions, explicit_lookups=0, lookup_budget=MAX_RETRIEVALS), **kwargs)


def explicit_plan(rera_plan, *numbers):
    return with_leads(rera_plan, [lead(ICA, n, reason="x") for n in numbers])


def test_each_act_gets_one_section_before_any_gets_a_second(rera_plan):
    plan = explicit_plan(rera_plan, "73", "74")
    queue = queue_for(plan, discovered("Act A", "1", "2") + discovered("Act B", "3", "4"))
    assert [(l.act_name, l.section) for l in queue.lookups] == [
        (ICA, "73"), (ICA, "74"), ("Act A", "1"), ("Act B", "3"), ("Act A", "2")]
    assert [(s.act_name, s.section, s.origin, s.reason) for s in queue.skipped] == [
        ("Act B", "4", "india_code_discovery", "over the 5-lookup limit")]


def test_a_later_act_is_not_starved_by_an_earlier_one(rera_plan):
    """Three explicit leads leave two lookups: one each, not both for Act A."""
    queue = queue_for(explicit_plan(rera_plan, "73", "74", "75"),
                      discovered("Act A", "1", "2") + discovered("Act B", "3", "4"))
    assert [l.section for l in queue.lookups] == ["73", "74", "75", "1", "3"]
    assert [s.section for s in queue.skipped] == ["2", "4"]


def test_explicit_leads_still_fill_the_queue_first(rera_plan):
    queue = queue_for(explicit_plan(rera_plan, "70", "71", "72", "73", "74"), discovered("Act A", "1") + discovered("Act B", "3"))
    assert [l.origin for l in queue.lookups] == ["user_explicit"] * MAX_RETRIEVALS
    assert [(s.section, s.reason) for s in queue.skipped] == [
        ("1", "over the 5-lookup limit"), ("3", "over the 5-lookup limit")]


def test_a_duplicate_does_not_use_up_an_act_s_first_slot(rera_plan):
    """ICA s.73 is already explicit, so the ICA's first discovered lookup is s.75."""
    queue = queue_for(explicit_plan(rera_plan, "73"),
                      discovered(ICA, "73", "75") + discovered("Act B", "3"), max_lookups=3)
    assert [l.section for l in queue.lookups] == ["73", "75", "3"]
    assert [(s.section, s.reason) for s in queue.skipped] == [("73", "duplicate of lookup 1")]


def test_two_acts_are_discovered_and_shared_end_to_end(rera_plan):
    """discover_for_plan offers every candidate; the queue then shares the lookups."""
    other = "Consumer Protection Act, 2019"
    explicit = [lead(ICA, n, reason="x") for n in ("73", "74", "75")]
    plan = with_leads(rera_plan, [lead(), lead(other), *explicit])

    def discover(request):
        result = offline_discover()(request.model_copy(update={"act_name": RERA}))  # RERA's records...
        if request.act_name != other:
            return result
        return result.model_copy(update={"act_name": other, "act_id": "CPA", "candidates": [  # ...relabelled
            c.model_copy(update={"act_name": other, "act_id": "CPA"}) for c in result.candidates]})

    discovery = discover_for_plan(plan, discover)
    assert len(discovery.provisions) == 4
    queue = build_retrieval_queue(plan, discovery)
    assert [(l.act_name, l.section) for l in queue.lookups[3:]] == [(RERA_IC, "19"), (other, "19")]
    assert [(s.act_name, s.section, s.reason) for s in queue.skipped] == [
        (RERA_IC, "18", "over the 5-lookup limit"), (other, discovery.provisions[3].candidate.section_number, "over the 5-lookup limit")]


def test_an_act_that_cannot_get_a_lookup_is_not_searched_and_says_why(rera_plan):
    searched = []

    def discover(request):
        searched.append(request.act_name)
        return offline_discover()(request)

    explicit = [lead(ICA, str(n), reason="x") for n in (70, 71, 72, 73)]
    plan = with_leads(rera_plan, [lead(), lead("Consumer Protection Act, 2019"), *explicit])
    discovery = discover_for_plan(plan, discover)
    assert searched == [RERA]
    assert "5-lookup budget" in discovery.leads[1].skipped_reason


# --- 13. Analyst suggestions are candidates, not guaranteed ------------------------------------------


def suggest(act, section, confidence="high", reason="x"):
    return {**lead(act, section, "analyst_suggestion", reason), "confidence": confidence}


def test_discovery_runs_for_an_act_with_only_analyst_suggestions(rera_plan):
    plan = with_leads(rera_plan, [suggest(RERA, "20"), suggest(RERA, "21")])
    discovery = discovery_for(plan)
    assert [d.lead_act for d in discovery.leads] == [RERA] and discovery.explicit_lookups == 0
    queue = build_retrieval_queue(plan, discovery)
    assert [(l.section, l.origin) for l in queue.lookups[2:]] == [("20", "analyst_suggestion"), ("21", "analyst_suggestion")]
    assert {l.origin for l in queue.lookups[:2]} == {"india_code_discovery"}


def test_the_stage_1_plan_no_longer_starves_rera(rera_plan):
    """Phase 8 stage 1: suggestions 73, 74, 18, 20, 21, 22 left no room for discovery."""
    plan = with_leads(rera_plan, [suggest(ICA, "73"), suggest(ICA, "74", "medium"), suggest(RERA, "18", reason="possession"),
                                  suggest(RERA, "20", reason="delay in possession"), suggest(RERA, "21", reason="refund interest"),
                                  suggest(RERA, "22", "medium")])
    discovery = discovery_for(plan)
    queue = build_retrieval_queue(plan, discovery)
    found = {l.section for l in queue.lookups if l.origin == "india_code_discovery"}
    assert found and len(queue.lookups) == MAX_RETRIEVALS
    assert "73" in {l.section for l in queue.lookups}  # ICA's turn: its best suggestion


def test_a_section_both_suggested_and_discovered_goes_first_and_once(rera_plan):
    plan = with_leads(rera_plan, [lead(), suggest(RERA, "18")])
    queue = build_retrieval_queue(plan, discovery_for(rera_plan))  # finds s.19, then s.18
    assert [(l.section, l.origin, l.analyst_suggested) for l in queue.lookups] == [
        ("18", "india_code_discovery", True), ("19", "india_code_discovery", False)]
    assert [(s.section, s.origin, s.reason) for s in queue.skipped] == [("18", "analyst_suggestion", "duplicate of lookup 1")]


def test_suggestions_compete_after_every_act_had_a_turn(rera_plan):
    """User's s.73; Act A discovered and suggested; Act B only suggested."""
    plan = with_leads(rera_plan, [lead(ICA, "73"), suggest("Act A", "9"), suggest("Act B", "7"), suggest("Act B", "8")])
    queue = queue_for(plan, discovered("Act A", "1", "2"))
    assert [(l.act_name, l.section, l.origin) for l in queue.lookups] == [
        (ICA, "73", "user_explicit"), ("Act A", "1", "india_code_discovery"), ("Act B", "7", "analyst_suggestion"),
        ("Act A", "2", "india_code_discovery"), ("Act A", "9", "analyst_suggestion")]
    assert [(s.section, s.reason) for s in queue.skipped] == [("8", "over the 5-lookup limit")]


def test_the_models_label_alone_does_not_make_a_section_user_explicit(rera_plan):
    """Labelled mentioned_by_user, but the query cites no section 18 (only '18 months')."""
    plan = with_leads(rera_plan, [lead(), lead(ICA, "73")])
    lying = plan.model_dump()
    lying["provision_leads"].append(lead(RERA, "20"))
    lying["original_query"] += " Possession is 20 months late."
    queue = build_retrieval_queue(ResearchPlan.model_validate(lying), discovery_for(rera_plan))
    assert [(l.section, l.origin) for l in queue.lookups] == [
        ("73", "user_explicit"), ("19", "india_code_discovery"), ("18", "india_code_discovery"), ("20", "analyst_suggestion")]


def test_flow_checks_the_real_query_not_the_models_copy(ica73_plan):
    """The model 'copies' a query citing Section 73; the user never wrote that."""
    real = "Can I claim compensation for breach, and a refund for delayed possession?"
    plan = ica73_plan.model_copy(update={"key_facts": KeyFacts(relationship=None, event=None, topic="compensation for breach")})
    flow, llm, statute_tool = flow_for([plan])  # the findings step has no reply: irrelevant here
    with pytest.raises(LegalResearchFlowError):
        flow.kickoff(inputs={"query": real})
    assert flow.state.plan.original_query == real
    assert "user_explicit" not in {l.origin for l in flow.state.retrieval.queue.lookups}


def test_findings_provenance_separates_user_analyst_and_discovery(rera_plan):
    plan = with_leads(rera_plan, [lead(ICA, "73"), suggest(ICA, "74"), lead(), suggest(RERA, "18")])
    discovery = discovery_for(rera_plan)
    run = retrieve_for_plan(plan, tool(), discovery)
    findings = attach_provenance(ResearchFindingsDraft.model_validate(honest_findings(plan, run, discovery)), plan,
                                 discovery.provisions)
    assert {p.section: (p.origin, p.from_plan) for p in findings.provisions} == {
        "73": ("user_explicit", True), "74": ("analyst_suggestion", True),
        "18": ("india_code_discovery", True), "19": ("india_code_discovery", False)}


# --- 14. Suggested sections are compared with their official titles ----------------------------------------


@pytest.mark.parametrize("section,reason,title,text,expected", [  # real titles; reasons from Phase 8 stage 1
    ("20", "Timeframe for possession and consequences of delay.",
     "Establishment and incorporation of Real Estate Regulatory Authority.", "The appropriate Government shall establish", "possible_mismatch"),
    ("21", "Compensation for delayed possession, including refund and interest.", "Composition of Authority.",
     "The Authority shall consist of a Chairperson", "possible_mismatch"),
    ("18", "Obligations of the promoter regarding possession of the project.", "Return of amount and compensation.",
     "If the promoter is unable to give possession, he shall ... withdraw from the project", "text_matches"),
    ("18", "Compensation for delay.", "Return of amount and compensation.", "", "title_matches"),
    ("18", "", "Return of amount and compensation.", "", "not_checked"),
])
def test_section_title_check(rera_plan, section, reason, title, text, expected):
    plan = with_leads(rera_plan, [suggest(RERA, section, reason=reason)])
    result = retrieve_statute(RERA, "18", client=india_code()).model_copy(update={"section_title": title, "text": text})
    check = check_section(plan.provision_leads[0], result)
    assert check.outcome == expected
    assert ("WARNING" in check.message and title in check.message) == (expected == "possible_mismatch")


def test_a_mismatch_warns_in_the_flow_but_keeps_the_section(ica73_plan):
    plan = with_leads(ica73_plan, [lead(ICA, "73"), suggest(ICA, "74", reason="Registration of partnership firms.")])
    run = retrieve_for_plan(plan, tool(), None)
    flow, llm, statute_tool = flow_for([plan, answer(honest_findings(plan, run))])
    findings = flow.kickoff(inputs={"query": plan.original_query})
    assert [(c.section, c.outcome) for c in flow.state.section_checks] == [("74", "possible_mismatch")]  # not the user's s.73
    assert "74" in {p.section for p in findings.provisions}  # the official text is still used
    assert [c["task"] for c in llm.calls] == ["legal_query_analysis", "legal_findings"]  # no extra LLM call
