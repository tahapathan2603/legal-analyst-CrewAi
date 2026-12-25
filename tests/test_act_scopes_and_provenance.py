"""Phase 8, before the diverse-query evaluation. Offline.

1. Each Act's discovery terms come only from the parts of the plan about it.
2. How a provision was found is explained by code, from its origin.
"""

import itertools
import json

import pytest

from src.schemas.research_findings import ProvisionReport, ProvisionResult, ResearchFindingsDraft
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import PROVENANCE_EXPLANATIONS
from src.guardrails.research_findings import attach_provenance
from src.tasks.legal_research import held_back_notes
from src.tasks.provision_discovery import _names_act, discover_for_plan, related_questions, search_terms_for
from src.tasks.retrieval_queue import retrieve_for_plan
from tests.test_findings_reliability import _weakened
from tests.test_flow_discovery import (
    ICA,
    RERA,
    answer,
    honest_findings,
    lead,
    offline_discover,
    rera_plan,  # noqa: F401  (pytest fixture)
    with_leads,
)
from tests.test_retrieval_queue import discovery_for, flow_for, suggest, tool

# Made-up Acts and vocabulary, so nothing here depends on real sections.
FISH, KITES, BELLS = "Fisheries Licensing Act, 1950", "Kite Safety Act, 1960", "Bell Foundry Act, 1970"


def question(n, text, issue="I1"):
    return {"question_id": f"Q{n}", "question": text, "related_issue_ids": [issue], "priority": "high",
            "source_types": ["statute"]}


@pytest.fixture
def three_issue_plan(plan_data) -> ResearchPlan:
    plan_data["provision_leads"] = [
        lead(FISH, reason="Trawler permits and netting quotas."),
        lead(KITES, reason="Glass-coated string injuring cyclists."),
        lead(BELLS, "12", "analyst_suggestion", reason="Bronze casting standards."),
    ]
    plan_data["research_questions"] = [
        question(1, "Does the Fisheries Licensing Act limit trawler tonnage?"),        # names its Act
        question(2, "What penalty follows when coated string wounds a pedestrian?"),   # names none: shares KITES' words
        question(3, "Which alloy ratios are allowed in bronze casting?"),              # names none: shares BELLS' words
    ]
    plan_data["key_concepts"] = ["netting seasons", "string manufacturers", "casting moulds",
                                 "wrongful dismissal", "quotas on bronze"]  # last two: no Act / two Acts equally
    return ResearchPlan.model_validate(plan_data)


def terms_of(plan) -> dict[str, list[str]]:
    return {l.act: search_terms_for(plan, l, max_terms=50) for l in plan.provision_leads}


# --- 1. Act-specific search terms ---------------------------------------------------------------


def test_each_act_gets_only_its_own_vocabulary(three_issue_plan):
    terms = {act: set(t) for act, t in terms_of(three_issue_plan).items()}
    assert {"trawler", "netting", "tonnage", "season"} <= terms[FISH]
    assert {"string", "cyclist", "pedestrian", "manufacturer"} <= terms[KITES]
    assert {"bronze", "casting", "alloy", "mould"} <= terms[BELLS]
    for a, b in itertools.combinations(terms.values(), 2):
        assert not a & b


def test_concepts_of_no_act_or_of_several_are_left_out(three_issue_plan):
    everything = set(itertools.chain(*terms_of(three_issue_plan).values()))
    assert not {"wrongful", "dismissal"} & everything
    fish, bells = terms_of(three_issue_plan)[FISH], terms_of(three_issue_plan)[BELLS]
    assert "bronze" not in fish and "quota" not in bells  # "quotas on bronze" fits both equally


def test_another_issues_text_cannot_change_an_acts_terms(three_issue_plan):
    """Add a whole unrelated issue (Act, question, concept): the other Acts' terms stay the same."""
    before = terms_of(three_issue_plan)
    data = three_issue_plan.model_dump()
    data["provision_leads"].append(lead("Beekeeping Act, 1980", reason="Hive inspections and honey labels."))
    data["research_questions"].append(question(4, "Does the Beekeeping Act require hive inspections every spring?"))
    data["key_concepts"].append("honey labels")
    after = terms_of(ResearchPlan.model_validate(data))
    assert {act: after[act] for act in before} == before


def test_terms_do_not_depend_on_the_order_of_issues(three_issue_plan):
    data = three_issue_plan.model_dump()
    for key in ("provision_leads", "research_questions", "key_concepts"):
        data[key].reverse()
    after = terms_of(ResearchPlan.model_validate(data))
    assert {a: set(t) for a, t in after.items()} == {a: set(t) for a, t in terms_of(three_issue_plan).items()}


def test_a_question_naming_two_acts_serves_both(three_issue_plan):
    data = three_issue_plan.model_dump()
    data["research_questions"].append(question(4, "Do the Fisheries Licensing Act and the Kite Safety Act cover harbours?"))
    plan = ResearchPlan.model_validate(data)
    ids = {l.act: [q.question_id for q in related_questions(plan, l)] for l in plan.provision_leads}
    assert ids == {FISH: ["Q1", "Q4"], KITES: ["Q2", "Q4"], BELLS: ["Q3"]}


@pytest.mark.parametrize("text,act,named", [
    ("rights under RERA", RERA, True),
    ("RERA (Real Estate (Regulation and Development) Act, 2016)", RERA, True),
    ("damages under the ICA", ICA, True),
    ("damages under the ICA", RERA, False),
    ("rights under RERA", ICA, False),
    ("the Indian Contract Act", ICA, True),
    ("consumer rights under CPA", "Consumer Protection Act, 2019", True),
    ("INDIA is a country; USE care", ICA, False),
])
def test_acts_are_recognised_by_name_or_acronym(text, act, named):
    assert _names_act(text, act) is named


def test_only_the_acts_own_terms_are_sent_to_india_code(three_issue_plan):
    sent = {}

    def discover(request):
        sent[request.act_name] = request.terms
        return offline_discover()(request)

    discover_for_plan(three_issue_plan, discover)
    assert sent == {l.act: search_terms_for(three_issue_plan, l) for l in three_issue_plan.provision_leads}
    assert all(len(t) <= 8 for t in sent.values())


# --- 2. Provenance is explained by code --------------------------------------------------------------


def result(**kw) -> ProvisionResult:
    return ProvisionResult(act_name=ICA, section="73", retrieval_status="retrieved", text_complete=True,
                           verification_status="unverified", source_url="u", section_title="t", from_plan=True, **kw)


@pytest.mark.parametrize("origin,explanation", [
    ("user_explicit", "Explicitly identified in the user's query."),
    ("analyst_suggestion", "Suggested by the query analyst."),
    ("india_code_discovery", "Identified through India Code section discovery."),
])
def test_explanation_follows_origin(origin, explanation):
    assert result(origin=origin).provenance == explanation == PROVENANCE_EXPLANATIONS[origin]


def test_origin_and_explanation_cannot_contradict():
    p = result(origin="user_explicit", provenance=PROVENANCE_EXPLANATIONS["india_code_discovery"])  # ignored
    assert p.provenance == PROVENANCE_EXPLANATIONS["user_explicit"]
    with pytest.raises(AttributeError):
        p.provenance = "something else"
    p.origin = "analyst_suggestion"
    assert p.model_dump()["provenance"] == PROVENANCE_EXPLANATIONS["analyst_suggestion"]


def test_the_model_has_no_field_to_explain_provenance_in():
    assert not {"note", "origin", "provenance", "from_plan"} & set(ProvisionReport.model_fields)
    schema = json.dumps(ResearchFindingsDraft.model_json_schema())
    assert not any(f'"{name}"' in schema for name in ("note", "origin", "provenance"))


def test_flow_explains_every_origin_correctly_despite_the_model(rera_plan):
    """Phase 8 stage 2: the model wrote 'India Code search found it' for the user's s.73."""
    plan = with_leads(rera_plan, [lead(ICA, "73"), suggest(ICA, "74"), lead(), suggest(ICA, "75"), suggest(ICA, "76")])
    discovery = discovery_for(plan)
    run = retrieve_for_plan(plan, tool(), discovery)
    reply = honest_findings(plan, run, discovery)
    for p in reply["provisions"]:
        p["note"] = p["provenance"] = "India Code search found it."
    reply["provisions"].append({**reply["provisions"][0], "section": "76", "retrieval_status": "not_attempted",
                                "text_complete": False, "source_url": None, "section_title": None})
    flow, llm, _ = flow_for([plan, answer(reply)])
    findings = flow.kickoff(inputs={"query": plan.original_query})

    expected = {"73": "user_explicit", "74": "analyst_suggestion", "75": "analyst_suggestion",
                "76": "analyst_suggestion", "19": "india_code_discovery", "18": "india_code_discovery"}
    looked_up = {l.section: l.origin for l in run.queue.lookups}
    assert looked_up == {s: o for s, o in expected.items() if s in looked_up}
    got = {p.section: p for p in findings.provisions}
    assert {s: p.origin for s, p in got.items()} == {s: expected[s] for s in got}
    assert all(p.provenance == PROVENANCE_EXPLANATIONS[p.origin] for p in got.values())
    assert "India Code search found it" not in findings.model_dump_json()
    assert got["76"].note == "Not looked up: over the 5-lookup limit."

    # Task 2 is not told about origins at all; the diagnostics have the same ones.
    assert "origin" not in llm.prompts[-1].split("RETRIEVED TEXT:")[1].split("Rules:")[0]
    assert {e.section: e.origin for e in flow.state.findings_diagnostics[0].evidence} == looked_up


def test_a_held_back_candidate_is_still_explained_as_discovered(rera_plan):
    """Phase 8 stage 3: weak candidates that were never looked up, reported as such."""
    plan = with_leads(rera_plan, [lead(ICA, "73"), lead()])
    discovery = discover_for_plan(plan, _weakened(["possession"]))
    weak = discovery.leads[0].decisions[0]
    assert not weak.retained
    run = retrieve_for_plan(plan, tool(), discovery)
    reported = honest_findings(plan, run, discovery)
    reported["provisions"].append({**reported["provisions"][0], "act_name": RERA, "section": weak.section_number,
                                   "retrieval_status": "not_attempted", "text_complete": False, "source_url": None,
                                   "section_title": None})
    notes = held_back_notes(discovery)
    p = attach_provenance(ResearchFindingsDraft.model_validate(reported), plan, discovery.provisions, notes, notes).provisions[-1]
    assert (p.origin, p.from_plan, p.retrieval_status) == ("india_code_discovery", False, "not_attempted")
    assert p.note == f"Not looked up: {weak.reason}."
