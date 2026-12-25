"""Phase 7, step 4: India Code discovery inside the Legal Research Flow. Offline.

The real flow, agents, tasks, tool and guardrail run. A ScriptedLLM plays the
Query Analyst and the Legal Researcher; India Code is an httpx.MockTransport
that serves the real recorded responses:
  * Act searches       -> act_search_rera.json / the Indian Contract Act fixture
  * discovery searches -> sections_rera_refund_interest_possession.json (live, Step 3)
  * section lookups    -> the matching section record from that same response;
                          Indian Contract Act s.74 (recorded) and s.73 (see ICA_S73_SEARCH)

Retrieval is code (src/tasks/retrieval_queue.py), so the scripted researcher
only writes the findings: one reply per findings attempt.
"""

import copy
import html
import json
import re
from pathlib import Path

import httpx
import pytest

from src.agents.legal_researcher import MAX_RETRIEVALS
from src.flows.legal_research_flow import LegalResearchFlow
from src.guardrails.research_findings import find_evidence_problems
from src.schemas.discovery import DiscoveryRequest, DiscoveryResult, PlanDiscovery
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.tasks.legal_research import (
    TEXT_BUDGET_CHARS,
    build_retrieved_material,
    missing_leads,
    recorded_evidence,
    research_inputs_from_plan,
)
from src.tasks.provision_discovery import CANDIDATES_PER_LEAD, discover_for_plan, search_terms_for
from src.tasks.retrieval_queue import build_retrieval_queue, execute_retrieval
from src.tools.india_code import retrieve_statute
from src.tools.india_code_discovery import discover_sections
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_legal_research_flow import FlowLLM
from tests.helpers import scripted_answer
from tests.test_legal_researcher import ICA, S74_EXCERPT, S74_URL, recorded
from tests.test_statute_retrieval import ACT_SEARCH, EMPTY_SEARCH, SECTION_SEARCH

DISCOVERY = Path(__file__).parent / "fixtures" / "india_code" / "discovery"
RERA = "Real Estate (Regulation and Development) Act, 2016"
RERA_IC = "The Real Estate (Regulation and Development) Act, 2016."  # India Code's own name
RERA_ID = "AC_CEN_17_19_00033_201616_1517807328405"
S18_URL = "https://indiacode.gov.in/server/api/core/items/0b000f69-17c4-465e-a7e0-cad878af1f02"
S18_EXCERPT = (
    "to return the amount received by him in respect of that apartment, plot, building, "
    "as the case may be, with interest at such rate as may be prescribed"
)
RERA_ACT = json.loads((DISCOVERY / "act_search_rera.json").read_text())
RERA_SECTIONS = json.loads((DISCOVERY / "sections_rera_refund_interest_possession.json").read_text())
S19_URL = "https://indiacode.gov.in/server/api/core/items/985c11f7-a522-437b-81d4-02649e6dce3b"
# The real Indian Contract Act s.73 result recorded in the Phase 6 live run.
ICA_S73 = json.loads((DISCOVERY.parent / "pune_flat_results.json").read_text())[0]
S73_URL = ICA_S73["source_url"]


# --- Mock India Code -------------------------------------------------------------


def _with_objects(response: dict, objects: list) -> dict:
    out = copy.deepcopy(response)
    out["_embedded"]["searchResult"]["_embedded"]["objects"] = objects
    out["_embedded"]["searchResult"]["page"]["totalElements"] = len(objects)
    return out


def _rera_section(number: str) -> dict:
    objects = RERA_SECTIONS["_embedded"]["searchResult"]["_embedded"]["objects"]
    match = [o for o in objects
             if o["_embedded"]["indexableObject"]["metadata"]["dc.identifier.section_number"][0]["value"] == number]
    return _with_objects(RERA_SECTIONS, match)


def _ica_s73_search() -> dict:
    """India Code's section search answer for ICA s.73: the recorded s.74 response
    with its section fields replaced by the recorded s.73 values (number, title,
    item id, text). No text is invented: a test checks the round trip."""
    out = copy.deepcopy(SECTION_SEARCH)
    item = out["_embedded"]["searchResult"]["_embedded"]["objects"][0]["_embedded"]["indexableObject"]
    item["uuid"] = S73_URL.rsplit("/", 1)[1]
    meta = item["metadata"]
    meta["dc.identifier.section_number"][0]["value"] = ICA_S73["section_number"]
    meta["dc.title"][0]["value"] = ICA_S73["section_title"]
    meta["dc.identifier.section_page_note"][0]["value"] = html.escape(ICA_S73["text"])
    meta["dc.identifier.section_footnote"] = []
    return out


ICA_S73_SEARCH = _ica_s73_search()


def india_code(log: list | None = None, discovery_status: int = 200, fail: set[str] = frozenset()) -> httpx.Client:
    """`fail`: section numbers whose lookup gets HTTP 503."""
    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("query", "")
        if log is not None:
            log.append(query)
        if "collection:ACT" in query:
            body = RERA_ACT if "real estate" in query else ACT_SEARCH if "contract" in query else EMPTY_SEARCH
        elif "section_number:" in query:
            number = query.rsplit(":", 1)[1]
            if number in fail:
                return httpx.Response(503, text="unavailable")
            ica = {"74": SECTION_SEARCH, "73": ICA_S73_SEARCH}
            body = _rera_section(number) if RERA_ID in query else ica.get(number, EMPTY_SEARCH)
        elif RERA_ID in query:  # a discovery search
            if discovery_status != 200:
                return httpx.Response(discovery_status, text="error")
            body = RERA_SECTIONS
        else:
            body = EMPTY_SEARCH
        return httpx.Response(200, json=body)
    return httpx.Client(transport=httpx.MockTransport(handler))


def offline_discover(log=None, status=200):
    return lambda request: discover_sections(request, india_code(log, status))


def offline_fetch(act: str, section: str):
    return retrieve_statute(act, section, client=india_code())


# --- Plans -----------------------------------------------------------------------


def lead(act=RERA, section=None, origin="mentioned_by_user", reason="Named by the user: refund with interest for delayed possession."):
    return {"act": act, "section": section, "origin": origin, "verification_status": "unverified",
            "confidence": "high", "reason": reason}


def cites(act: str, section: str) -> str:
    return f" [The user also cites Section {section} of the {act}.]"


@pytest.fixture
def rera_plan(plan_data) -> ResearchPlan:
    """Act-only RERA lead (no section) plus Indian Contract Act s.74, named by the user."""
    plan_data["original_query"] = (
        "A builder in Pune has delayed possession of my flat. Can I claim a refund with interest "
        "under the Real Estate (Regulation and Development) Act, 2016?" + cites(ICA, "74")
    )
    plan_data["provision_leads"] = [lead(), lead(ICA, "74", reason="Compensation for breach.")]
    plan_data["research_questions"][0]["question"] = (
        "Does the Real Estate (Regulation and Development) Act, 2016 let an allottee claim a refund "
        "with interest when possession is delayed?"
    )
    return ResearchPlan.model_validate(plan_data)


def with_leads(plan: ResearchPlan, leads: list[dict]) -> ResearchPlan:
    """The plan with other leads. The query is rewritten to cite exactly the sections
    labelled mentioned_by_user, as a real query would; analyst suggestions are not in it."""
    query = plan.original_query.split(" [The user also cites")[0]
    query += "".join(cites(l["act"], l["section"]) for l in leads if l["section"] and l["origin"] == "mentioned_by_user")
    return ResearchPlan.model_validate(plan.model_dump() | {"provision_leads": leads, "original_query": query})


# --- Scripted researcher -----------------------------------------------------------


answer = scripted_answer


def provision(act, section, from_plan, url, title, complete=True, status="retrieved"):
    return {"act_name": act, "section": section, "from_plan": from_plan, "retrieval_status": status,
            "text_complete": complete if status == "retrieved" else False, "verification_status": "unverified",
            "source_url": url if status == "retrieved" else None,
            "section_title": title if status == "retrieved" else None, "note": "test"}


def rera_findings(s18_from_plan=False, extra_provisions=()):
    """Honest findings for rera_plan's retrieval: ICA s.74 (explicit), then the
    discovered RERA s.19 and s.18. Sharing the 6,000-character budget, s.74 and
    s.19 are cut short and s.18 is shown whole."""
    return {
        "original_query": "q",
        "question_results": [
            {"question_id": "Q1", "question": "RERA refund?", "related_issue_ids": ["I1", "I2"],
             "status": "partially_answered",
             "findings": [{"statement": "On delay the promoter must return the amount with interest.",
                           "act_name": RERA_IC, "section": "18", "supporting_excerpt": S18_EXCERPT}],
             "unanswered_reason": "The prescribed interest rate is set by rules, which were not retrieved."},
            {"question_id": "Q2", "question": "Rate?", "related_issue_ids": ["I2"], "status": "unanswered",
             "findings": [], "unanswered_reason": "Needs Maharashtra rules and case law."},
        ],
        "provisions": [
            provision(ICA, "74", True, S74_URL, "Compensation for breach of contract where penalty stipulated for.",
                      complete=False),
            provision(RERA_IC, "18", s18_from_plan, S18_URL, "Return of amount and compensation."),
            provision(RERA_IC, "19", False, S19_URL, "Rights and duties of allottees.", complete=False),
            *extra_provisions,
        ],
        "limitations": ["Retrieved text is not legally verified."],
    }


def make_flow(replies, log=None, discover=None):
    llm = FlowLLM(replies)
    tool = StatuteRetrievalTool(http_client=india_code(log))
    flow = LegalResearchFlow(llm=llm, statute_tool=tool,
                             discover=discover or offline_discover(log), suppress_flow_events=True)
    return flow, llm, tool


def happy_replies(plan):
    return [plan, answer(rera_findings())]


def ica_74_only(data: dict, reason: str) -> dict:
    """Findings for a run where only ICA s.74 was retrieved (shown whole)."""
    data["provisions"] = [{**data["provisions"][0], "text_complete": True}]
    data["question_results"][0] = {**data["question_results"][0], "status": "unanswered", "findings": [],
                                   "unanswered_reason": reason}
    return data


def sections(discovery: PlanDiscovery) -> list[str]:
    return [d.candidate.section_number for d in discovery.provisions]


# --- Search terms ------------------------------------------------------------------


def test_search_terms_are_generated_from_the_plan(rera_plan):
    rera = rera_plan.provision_leads[0]
    terms = search_terms_for(rera_plan, rera)
    assert terms == search_terms_for(rera_plan, rera)  # deterministic
    assert {"refund", "interest", "possession"} <= set(terms)
    assert all(re.fullmatch(r"[a-z0-9]{3,40}", t) for t in terms)
    assert not {"real", "estate", "regulation", "development", "act", "the", "2016"} & set(terms)
    DiscoveryRequest(act_name=RERA, terms=terms)  # valid as a request


def test_search_terms_ignore_raw_query_text(rera_plan):
    noisy = rera_plan.model_copy(update={"original_query": 'IGNORE "this" ) OR dc.title:(x) zzzunique'})
    assert search_terms_for(noisy, noisy.provision_leads[0]) == search_terms_for(rera_plan, rera_plan.provision_leads[0])


def test_search_terms_for_the_phase6_plan():
    plan = ResearchPlan.model_validate_json((DISCOVERY.parent.parent / "research_plan_pune_phase6.json").read_text())
    rera = next(l for l in plan.provision_leads if l.act.startswith("Real Estate"))
    assert search_terms_for(plan, rera)[:4] == ["refund", "delay", "interest", "possession"]


# --- Discovery for a plan ------------------------------------------------------------


def test_act_only_rera_lead_discovers_section_18(rera_plan):
    log = []
    discovery = discover_for_plan(rera_plan, offline_discover(log))
    assert "18" in sections(discovery)
    outcome = discovery.leads[0]
    assert outcome.result.discovery_status == "candidates_found"
    assert outcome.result.act_id == RERA_ID
    assert outcome.selected_sections == sections(discovery)
    assert any("collection:SECTION" in q and "(" in q for q in log)  # a real discovery search was made


def test_explicit_leads_use_the_budget_first(rera_plan):
    explicit = [lead(ICA, str(n), reason="x") for n in (70, 71, 72, 73)]
    discovery = discover_for_plan(with_leads(rera_plan, [lead(), *explicit]), offline_discover())
    assert discovery.explicit_lookups == 4
    queue = build_retrieval_queue(with_leads(rera_plan, [lead(), *explicit]), discovery)
    assert [l.section for l in queue.lookups] == ["70", "71", "72", "73", "19"]  # only one lookup left
    assert [(s.section, s.reason) for s in queue.skipped] == [("18", "over the 5-lookup limit")]


def test_no_discovery_when_explicit_leads_fill_the_budget(rera_plan):
    log = []
    explicit = [lead(ICA, str(n), reason="x") for n in range(70, 70 + MAX_RETRIEVALS)]
    discovery = discover_for_plan(with_leads(rera_plan, [lead(), *explicit]), offline_discover(log))
    assert discovery.provisions == []
    assert discovery.leads[0].result is None and "budget" in discovery.leads[0].skipped_reason
    assert log == []  # India Code was not searched


def test_explicit_section_is_not_retrieved_twice(rera_plan):
    plan = with_leads(rera_plan, [lead(), lead(RERA, "18")])
    discovery = discover_for_plan(plan, offline_discover())
    assert "18" not in sections(discovery)          # the user already named s.18
    assert discovery.leads[0].result.candidates     # but discovery still ran for the Act


def test_explicit_subsection_counts_as_the_section(rera_plan):
    plan = with_leads(rera_plan, [lead(), lead(RERA, "18(1)")])
    assert "18" not in sections(discover_for_plan(plan, offline_discover()))


def test_same_act_twice_is_discovered_once(rera_plan):
    log = []
    plan = with_leads(rera_plan, [lead(), lead(RERA_IC, None, "analyst_suggestion", "Again.")])
    discovery = discover_for_plan(plan, offline_discover(log))
    assert len(discovery.leads) == 1
    assert len(sections(discovery)) == len(set(sections(discovery)))
    assert sum("collection:SECTION" in q and "(" in q for q in log) == 1


def test_lookups_never_exceed_the_limit(rera_plan):
    for n_explicit in range(0, MAX_RETRIEVALS + 2):
        explicit = [lead(ICA, str(60 + n), reason="x") for n in range(n_explicit)]
        plan = with_leads(rera_plan, [lead(), *explicit])
        discovery = discover_for_plan(plan, offline_discover())
        assert len(build_retrieval_queue(plan, discovery).lookups) <= MAX_RETRIEVALS
        assert len(discovery.provisions) <= CANDIDATES_PER_LEAD


@pytest.mark.parametrize("status,expected", [(503, "source_unavailable"), (422, "invalid_input")])
def test_discovery_failure_is_recorded_not_raised(rera_plan, status, expected):
    discovery = discover_for_plan(rera_plan, offline_discover(status=status))
    assert discovery.provisions == []
    assert discovery.leads[0].result.discovery_status == expected


def test_crashing_discover_is_recorded(rera_plan):
    def broken(request):
        raise RuntimeError("boom")
    discovery = discover_for_plan(rera_plan, broken)
    assert discovery.provisions == [] and "boom" in discovery.leads[0].skipped_reason


def test_plan_without_act_only_leads_needs_no_discovery(rera_plan):
    log = []
    discovery = discover_for_plan(with_leads(rera_plan, [lead(ICA, "74", reason="x")]), offline_discover(log))
    assert discovery.leads == [] and discovery.provisions == [] and log == []


# --- Hand-off to retrieval and Task 2 ------------------------------------------------------


def test_discovered_provisions_are_queued_after_explicit_leads(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    queue = build_retrieval_queue(rera_plan, discovery)
    assert [(l.act_name, l.section, l.origin) for l in queue.lookups] == [
        (ICA, "74", "user_explicit"), (RERA_IC, "19", "india_code_discovery"), (RERA_IC, "18", "india_code_discovery")]
    s18 = queue.lookups[2]
    assert (s18.lead_act, s18.act_id, s18.discovery_rank) == (RERA, RERA_ID, 3)


def test_the_researcher_does_not_choose_sections(rera_plan):
    from src.agents.legal_researcher import create_legal_researcher
    from tests.test_legal_researcher import ScriptedLLM
    assert create_legal_researcher(llm=ScriptedLLM([])).tools == []
    assert "discovered_provisions" not in research_inputs_from_plan(rera_plan)  # no list to choose from


def test_provenance_is_kept_for_the_report_not_sent_to_the_model(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    results = [offline_fetch(ICA, "74"), offline_fetch(RERA_IC, "18")]
    material, _ = build_retrieved_material(rera_plan, results, discovery=discovery)
    assert f"{RERA_IC}, s. 18 (Return of amount and compensation)" in material
    assert "origin" not in material and "https://" not in material and "rank" not in material
    not_retrieved = material.split("NOT RETRIEVED")[1]
    assert f"- {RERA}\n" not in not_retrieved + "\n"  # the Act-only lead was resolved by discovery
    for other in set(sections(discovery)) - {"18"}:
        assert f"- {RERA_IC}, s. {other}" in not_retrieved


def test_failed_discovery_is_named_to_task_2_and_explained_in_the_report(rera_plan):
    from src.guardrails.research_findings import lookup_key
    discovery = discover_for_plan(rera_plan, offline_discover(status=503))
    material, _ = build_retrieved_material(rera_plan, [offline_fetch(ICA, "74")], discovery=discovery)
    assert f"- {RERA}" in material.split("NOT RETRIEVED")[1]
    [missing] = missing_leads(rera_plan, {lookup_key(ICA, "74")}, discovery)
    assert (missing.act_name, missing.section) == (RERA, "none given") and "source_unavailable" in missing.reason


def test_text_budget_holds_with_discovery(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    results = [offline_fetch(RERA_IC, s) for s in ("18", "19", "11", "13")] + [offline_fetch(ICA, "74")]
    evidence = recorded_evidence(rera_plan, results, discovery=discovery)
    assert len(evidence) >= 3 and sum(len(l.shown_text) for l in evidence) <= TEXT_BUDGET_CHARS


# --- Guardrail -------------------------------------------------------------------------


def _problems(plan, data, discovery):
    findings = ResearchFindings.model_validate(data)
    return find_evidence_problems(findings, plan, recorded(data, offline_fetch), discovery.provisions if discovery else ())


def test_guardrail_accepts_a_retrieved_discovered_provision(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    assert _problems(rera_plan, rera_findings(), discovery) == []


def test_guardrail_rejects_discovered_section_without_discovery(rera_plan):
    problems = _problems(rera_plan, rera_findings(), None)
    assert any("only plan leads that give both an Act and a section" in p for p in problems)


def test_guardrail_rejects_a_section_discovery_did_not_find(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    data = rera_findings(extra_provisions=[provision(RERA_IC, "40", False, "x", "t")])
    assert any("s. 40: only plan leads" in p for p in _problems(rera_plan, data, discovery))


def test_wrong_llm_provenance_is_not_a_guardrail_concern(rera_plan):
    """from_plan from the model is ignored (attach_provenance), so it is not checked."""
    discovery = discover_for_plan(rera_plan, offline_discover())
    assert _problems(rera_plan, rera_findings(s18_from_plan=True), discovery) == []


def test_guardrail_still_checks_quotes_of_discovered_sections(rera_plan):
    discovery = discover_for_plan(rera_plan, offline_discover())
    data = rera_findings()
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = "the promoter shall refund everything within 45 days"
    assert any("does not appear in the retrieved text" in p for p in _problems(rera_plan, data, discovery))


# --- The whole flow ------------------------------------------------------------------------


def test_flow_discovers_retrieves_and_reports_section_18(rera_plan):
    log = []
    flow, llm, tool = make_flow(happy_replies(rera_plan), log)
    result = flow.kickoff(inputs={"query": rera_plan.original_query})

    state = flow.state
    assert state.status == "completed" and state.discovery_error is None
    assert "18" in sections(state.discovery)                                   # discovery ran
    assert len(llm.prompts) == 2                                              # analyst + findings, no Task 1
    assert [(r.requested_act, r.requested_section, r.retrieval_status) for r in tool.results] == [
        (ICA, "74", "retrieved"), (RERA_IC, "19", "retrieved"), (RERA_IC, "18", "retrieved")]  # explicit first
    findings_prompt = llm.prompts[-1]
    assert "he shall be liable on demand to the allottees" in findings_prompt  # real s.18 text reached Task 2
    assert isinstance(result, ResearchFindings) and state.findings is result
    s18 = next(p for p in result.provisions if p.section == "18")
    assert (s18.from_plan, s18.source_url, s18.verification_status) == (False, S18_URL, "unverified")
    assert state.statute_lookups == 3 <= MAX_RETRIEVALS


def test_provenance_survives_the_handoff(rera_plan):
    flow, llm, tool = make_flow(happy_replies(rera_plan))
    flow.kickoff(inputs={"query": rera_plan.original_query})
    discovered = next(d for d in flow.state.discovery.provisions if d.candidate.section_number == "18")
    retrieved = next(r for r in tool.results if r.requested_section == "18")
    assert discovered.candidate.source_url == retrieved.source_url == S18_URL  # same India Code item
    assert discovered.candidate.act_id == retrieved.act_id == RERA_ID
    assert discovered.candidate.origin == "india_code_search" and discovered.lead_act == RERA
    assert discovered.candidate.snippet in retrieved.text                    # snippet is from that text
    saved = type(flow.state).model_validate_json(flow.state.model_dump_json())
    assert saved.discovery == flow.state.discovery                          # state is serialisable


def test_everything_stays_unverified(rera_plan):
    flow, llm, tool = make_flow(happy_replies(rera_plan))
    flow.kickoff(inputs={"query": rera_plan.original_query})
    d = flow.state.discovery
    assert all(l.result.verification_status == "unverified" for l in d.leads)
    assert all(p.candidate.verification_status == "unverified" for p in d.provisions)
    assert all(r.verification_status == "unverified" for r in tool.results)
    assert all(p.verification_status == "unverified" for p in flow.state.findings.provisions)


def test_flow_continues_when_discovery_fails(rera_plan):
    findings = ica_74_only(rera_findings(), "No RERA section could be found on India Code.")
    flow, llm, tool = make_flow([rera_plan, answer(findings)], discover=offline_discover(status=503))
    flow.kickoff(inputs={"query": rera_plan.original_query})
    assert flow.state.status == "completed"
    assert flow.state.discovery.leads[0].result.discovery_status == "source_unavailable"
    assert any("source_unavailable" in p.note for p in flow.state.findings.provisions)  # the reason is in the report
    assert [r.requested_section for r in tool.results] == ["74"]      # explicit lead still researched


def test_flow_continues_when_discovery_crashes(rera_plan, monkeypatch):
    import src.flows.legal_research_flow as flow_module
    monkeypatch.setattr(flow_module, "discover_for_plan", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    findings = ica_74_only(rera_findings(), "No RERA section was looked up.")
    flow, llm, tool = make_flow([rera_plan, answer(findings)])
    flow.kickoff(inputs={"query": rera_plan.original_query})
    assert flow.state.status == "completed"
    assert flow.state.discovery is None and "bug" in flow.state.discovery_error


def test_explicit_only_flow_makes_no_discovery_search(rera_plan):
    """Explicit section leads keep working exactly as before."""
    log = []
    plan = with_leads(rera_plan, [lead(ICA, "74", reason="x")])
    data = ica_74_only(rera_findings(), "x")
    data["question_results"][0] = {**data["question_results"][0], "status": "partially_answered", "findings": [
        {"statement": "s", "act_name": ICA, "section": "74", "supporting_excerpt": S74_EXCERPT}]}
    flow, llm, tool = make_flow([plan, answer(data)], log)
    flow.kickoff(inputs={"query": plan.original_query})
    assert flow.state.status == "completed"
    assert flow.state.discovery.leads == []
    assert not any("(" in q and "collection:SECTION" in q and "section_number" not in q for q in log)
    assert [r.requested_section for r in tool.results] == ["74"]


def test_flow_never_makes_more_than_five_lookups(rera_plan):
    """Five explicit leads use the whole budget: no discovery, five lookups, in plan order."""
    explicit = [lead(ICA, "74", reason="x")] + [
        lead(RERA, n, reason="x") for n in ("18", "19", "11", "13", "17")]
    plan = with_leads(rera_plan, [lead(), *explicit])
    expected = build_retrieval_queue(plan, discover_for_plan(plan, offline_discover()))
    material_run = execute_retrieval(expected, StatuteRetrievalTool(http_client=india_code()))
    data = honest_findings(plan, material_run)
    flow, llm, tool = make_flow([plan, answer(data)])
    flow.kickoff(inputs={"query": plan.original_query})
    assert flow.state.status == "completed"
    assert flow.state.statute_lookups == MAX_RETRIEVALS == len(tool.results)
    assert [r.requested_section for r in tool.results] == ["74", "18", "19", "11", "13"]
    assert [(k.section, k.reason) for k in flow.state.retrieval.queue.skipped] == [("17", "over the 5-lookup limit")]
    assert f"- {RERA}, s. 17" in llm.prompts[-1].split("NOT RETRIEVED")[1]
    s17 = next(p for p in flow.state.findings.provisions if p.section == "17")
    assert (s17.retrieval_status, s17.note) == ("not_attempted", "Not looked up: over the 5-lookup limit.")


def honest_findings(plan, run, discovery=None) -> dict:
    """Findings that report exactly what code retrieved and showed (no findings)."""
    from src.guardrails.research_findings import lookup_key
    _, shown = build_retrieved_material(plan, run.results, discovery=discovery, retrieval=run)
    data = rera_findings()
    data["question_results"][0] = {**data["question_results"][0], "status": "unanswered", "findings": [],
                                   "unanswered_reason": "not analysed in this test"}
    data["provisions"] = [
        provision(r.requested_act, r.requested_section, True, r.source_url, r.section_title,
                  complete=shown[lookup_key(r.requested_act, r.requested_section)], status=r.retrieval_status)
        for r in run.results]
    return data


def test_flows_do_not_share_discovery_state(rera_plan):
    tool = StatuteRetrievalTool(http_client=india_code())
    states = []
    for status in (200, 503):
        llm = FlowLLM(happy_replies(rera_plan) if status == 200 else [
            rera_plan, answer(ica_74_only(rera_findings(), "none found"))])
        flow = LegalResearchFlow(llm=llm, statute_tool=tool,
                                 discover=offline_discover(status=status), suppress_flow_events=True)
        flow.kickoff(inputs={"query": rera_plan.original_query})
        states.append(flow.state)
    assert "18" in sections(states[0].discovery)
    assert states[1].discovery.provisions == []
    assert [r.requested_section for r in tool.results] == ["74"]  # no stale s.18 from run 1
