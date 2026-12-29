"""The Flow from the choice of sections to the report. Offline.

The real flow, agents, tasks and guardrails run on India Code's recorded text (tests/acts.py).
One scripted model plays the analyst, the choice of sections and the researcher.
"""

import pytest

from src.flows.legal_research_flow import LegalResearchFlowError
from src.guardrails.research_findings import find_evidence_problems, lookup_key
from src.schemas.research_findings import ResearchFindings, ResearchFindingsDraft
from src.schemas.research_plan import KeyFacts, ResearchPlan
from src.tasks.legal_research import TEXT_BUDGET_CHARS, build_retrieved_material, missing_leads, recorded_evidence
from src.tasks.section_picker import SectionPicks
from src.tasks.source_notes import source_notes
from tests.acts import (
    ACTS,
    ICA,
    ICA_ID,
    ICA_S73,
    RERA,
    RERA_ID,
    S18_EXCERPT,
    S18_URL,
    S19_URL,
    S73_EXCERPT,
    S73_URL,
    S74_URL,
    Store,
    lead,
    make_flow,
    provision,
    read_sections,
    rera_findings,
    with_leads,
)
from tests.helpers import scripted_answer as answer


def order(run) -> list[tuple]:
    return [(o.lookup.position, o.lookup.act_name, o.lookup.section, o.lookup.origin) for o in run.outcomes]


def honest_findings(plan, run) -> dict:
    """Findings that report exactly what was read and shown, with Q1 answered from s. 73 and s. 18."""
    data = rera_findings()
    data["provisions"] = [
        provision(l.result.requested_act, l.result.requested_section, l.result.source_url, l.result.section_title,
                  complete=l.text_complete, status=l.result.retrieval_status) for l in recorded_evidence(plan, run.results)]
    read = {p["section"] for p in data["provisions"]}
    data["question_results"][0]["findings"] = [f for f in (
        {"statement": "Damages for breach cover loss arising naturally from it.", "act_name": ICA,
         "section": "73", "supporting_excerpt": S73_EXCERPT},
        {"statement": "On delay the promoter must return the amount with interest.", "act_name": RERA,
         "section": "18", "supporting_excerpt": S18_EXCERPT}) if f["section"] in read]
    return data


def problems_in(data: dict, plan, run) -> list[str]:
    """The evidence check, against exactly what was read and shown."""
    return find_evidence_problems(ResearchFindingsDraft.model_validate(data), plan, recorded_evidence(plan, run.results))


# --- The recorded text -------------------------------------------------------------------


def test_the_offline_acts_are_the_recorded_text():
    [s73, s74] = ACTS[ICA_ID]
    assert (s73.number, s73.text, s73.source_url, s73.title) == ("73", ICA_S73["text"], S73_URL, ICA_S73["section_title"])
    assert s74.source_url == S74_URL and s74.text.startswith("^1[When a contract has been broken") and "(g) A borrows Rs. 100" in s74.text
    assert "<" not in s74.text and len(s74.footnotes) == 4 and s74.footnotes[0].startswith("^1. Subs. by Act 6 of 1899")
    assert {"11", "13", "17", "18", "19"} <= {s.number for s in ACTS[RERA_ID]}


# --- From the choice to the report ---------------------------------------------------------


@pytest.mark.usefixtures("nothing_added")
def test_the_flow_reads_the_named_section_first_then_the_chosen_ones(ica73_plan):
    expected = read_sections(ica73_plan, "19", "18")
    flow, llm = make_flow([ica73_plan, answer(honest_findings(ica73_plan, expected))])
    result = flow.kickoff(inputs={"query": ica73_plan.original_query})
    state = flow.state
    assert isinstance(result, ResearchFindings) and state.findings is result and state.status == "completed"
    assert order(state.retrieval) == order(expected) == [
        (1, ICA, "73", "user_explicit"), (2, RERA, "19", "section_picker"), (3, RERA, "18", "section_picker")]
    assert state.statute_lookups == 3
    prompt = llm.prompts[-1]
    assert ICA_S73["text"][:300] in prompt and "he shall be liable on demand to the allottees" in prompt  # the real texts
    assert {p.section: p.source_url for p in result.provisions} == {"73": S73_URL, "19": S19_URL, "18": S18_URL}
    assert [c.step for c in flow.calls.calls] == ["analyse_query", "pick_sections", "research_plan"]


def test_the_state_can_be_saved_and_loaded(rera_plan):
    flow, _ = make_flow([rera_plan, answer(rera_findings())])
    flow.kickoff(inputs={"query": rera_plan.original_query})
    saved = type(flow.state).model_validate_json(flow.state.model_dump_json())
    assert (saved.retrieval, saved.findings) == (flow.state.retrieval, flow.state.findings)


def test_the_acts_are_read_once_even_if_the_answer_is_refused(ica73_plan):
    good = honest_findings(ica73_plan, read_sections(ica73_plan, "19", "18"))
    bad = honest_findings(ica73_plan, read_sections(ica73_plan, "19", "18"))
    for finding in bad["question_results"][0]["findings"]:
        finding["supporting_excerpt"] = "Words that no section contains, whatever the model says."
    store = Store()
    flow, llm = make_flow([ica73_plan, answer(bad), answer(good)], store=store)
    flow.kickoff(inputs={"query": ica73_plan.original_query})
    assert [a.outcome for a in flow.state.findings_diagnostics] == ["rejected", "accepted"]
    assert store.asked == [RERA_ID, ICA_ID] and len(llm.pick_prompts) == 1


def test_an_act_that_cannot_be_read_is_reported_and_the_rest_is_used(ica73_plan):
    store = Store({ICA_ID: ACTS[ICA_ID]})
    data = honest_findings(ica73_plan, read_sections(ica73_plan, store=store))
    flow, llm = make_flow([ica73_plan, answer(data)], store=store)
    result = flow.kickoff(inputs={"query": ica73_plan.original_query})
    assert {p.section: p.retrieval_status for p in result.provisions} == {"73": "retrieved", "none given": "not_attempted"}
    assert f"- {RERA}" in llm.prompts[-1].split("NOT RETRIEVED")[1]
    assert any(l.startswith(f"{RERA} was not read: India Code did not answer") for l in result.limitations)


def test_an_error_while_choosing_stops_the_flow_before_the_researcher(ica73_plan, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("a bug near gsk_" + "a" * 40)

    monkeypatch.setattr("src.tasks.section_picker.load_contents", broken)
    flow, llm = make_flow([ica73_plan])
    with pytest.raises(LegalResearchFlowError, match="a bug near"):
        flow.kickoff(inputs={"query": ica73_plan.original_query})
    state = flow.state
    assert (state.status, state.failed_step, state.failure.completed_steps) == ("failed", "choose_sections", ["analyse_query"])
    assert [c["task"] for c in llm.calls] == ["legal_query_analysis"] and "gsk_a" not in state.model_dump_json()


@pytest.mark.usefixtures("nothing_added")
def test_the_flow_checks_the_real_query_not_the_models_copy(ica73_plan):
    """The model 'copies' a query citing Section 73; the user never wrote that."""
    real = "Can I claim compensation for breach, and a refund for delayed possession?"
    plan = ica73_plan.model_copy(update={"key_facts": KeyFacts(relationship=None, event=None, topic="compensation for breach")})
    flow, _ = make_flow([plan, answer(rera_findings())], read=("18",))
    flow.kickoff(inputs={"query": real})
    assert flow.state.plan.original_query == real
    assert order(flow.state.retrieval) == [(1, RERA, "18", "section_picker")]


def test_the_models_label_alone_does_not_make_a_section_the_users(rera_plan):
    """Labelled mentioned_by_user, but the query cites no section 18 (only '18 months')."""
    data = with_leads(rera_plan, [lead(), lead(ICA, "73")]).model_dump()
    data["provision_leads"].append(lead(RERA, "18"))
    data["original_query"] += " Possession is 18 months late."
    assert order(read_sections(ResearchPlan.model_validate(data))) == [(1, ICA, "73", "user_explicit")]


@pytest.mark.parametrize("reply, reason", [("not json", "could not be read"), (SectionPicks(picks=[]), "no fitting section")])
def test_if_the_model_cannot_choose_code_does_and_the_report_says_so(rera_plan, reply, reason):
    query = "Can I claim a refund for my late flat?"  # names no section, so nothing is read for certain
    plan = ResearchPlan.model_validate(rera_plan.model_dump() | {
        "original_query": query, "provision_leads": [lead()], "key_facts": {"relationship": None, "event": None, "topic": query}})
    flow, _ = make_flow([plan, reply, answer(rera_findings())], read=None)
    result = flow.kickoff(inputs={"query": query})
    picker = flow.state.retrieval.picker
    assert flow.state.status == "completed" and picker.chosen_by == "words" and reason in picker.problem
    assert "Expecting value" not in picker.problem  # plain words, not the parser's
    assert "18" in {p.section for p in result.provisions} and {p.origin for p in result.provisions} == {"word_match"}
    assert any("chosen by shared words" in l and "more likely to be missing" in l for l in result.limitations)
    assert not any("chosen by the model" in l.lower() for l in result.limitations)


def test_without_any_act_the_run_still_ends_with_an_honest_report(rera_plan):
    nothing = rera_findings()
    nothing["question_results"][0] |= {"status": "unanswered", "findings": []}
    flow, llm = make_flow([rera_plan, answer(nothing)], store=Store({}))
    result = flow.kickoff(inputs={"query": rera_plan.original_query})
    assert llm.pick_prompts == [] and "RETRIEVED TEXT:\n(none)" in llm.prompts[-1]
    assert any("none of the Acts named in the plan could be read" in l for l in result.limitations)
    assert not any(q.findings for q in result.question_results)


# --- What may be reported ----------------------------------------------------------------------


def test_honest_findings_pass(ica73_plan):
    run = read_sections(ica73_plan, "19", "18")
    assert problems_in(honest_findings(ica73_plan, run), ica73_plan, run) == []


def test_findings_that_leave_out_a_section_that_was_read_are_rejected(ica73_plan):
    run = read_sections(ica73_plan, "19", "18")
    data = honest_findings(ica73_plan, run)
    data["provisions"] = data["provisions"][1:]
    data["question_results"][0]["findings"] = data["question_results"][0]["findings"][1:]
    assert any("A provision that was looked up is missing from provisions (indian contract act 1872, s. 73)" in p
               for p in problems_in(data, ica73_plan, run))


def test_findings_cannot_claim_a_section_that_was_not_read(ica73_plan):
    claims = honest_findings(ica73_plan, read_sections(ica73_plan, "19", "18"))
    problems = problems_in(claims, ica73_plan, read_sections(ica73_plan))  # only s. 73 was read
    assert any("s. 18: this provision was not looked up in this run" in p for p in problems)


@pytest.mark.usefixtures("nothing_added")
def test_the_list_of_provisions_does_not_depend_on_the_model(ica73_plan):
    data = honest_findings(ica73_plan, read_sections(ica73_plan, "18"))
    data["provisions"] = []
    data["question_results"][0]["findings"] = data["question_results"][0]["findings"][1:]  # ignores s. 73
    flow, _ = make_flow([ica73_plan, answer(data)], read=("18",))
    findings = flow.kickoff(inputs={"query": ica73_plan.original_query})
    assert [(p.section, p.retrieval_status, p.source_url) for p in findings.provisions] == [
        ("73", "retrieved", S73_URL), ("18", "retrieved", S18_URL)]


def test_quote_from_text_that_was_not_shown_is_rejected(ica73_plan, monkeypatch):
    """s. 73 is cut. A true quote from the unseen part is not evidence the researcher had."""
    run = read_sections(ica73_plan, "19", "18")
    evidence = recorded_evidence(ica73_plan, run.results, 6000)
    data = honest_findings(ica73_plan, run)
    for p, l in zip(data["provisions"], evidence):
        p["text_complete"] = l.text_complete
    check = lambda: find_evidence_problems(ResearchFindingsDraft.model_validate(data), ica73_plan, evidence)  # noqa: E731
    assert check() == []
    data["question_results"][0]["findings"][0]["supporting_excerpt"] = ICA_S73["text"].strip()[-80:]
    [problem] = check()
    assert "does not appear in the retrieved text" in problem


# --- The evidence for the researcher ----------------------------------------------------------------


def test_the_researcher_sees_text_and_no_records(rera_plan):
    run = read_sections(rera_plan, "18", store=Store({RERA_ID: ACTS[RERA_ID]}))
    material = build_retrieved_material(rera_plan, run)
    assert f"{RERA}, s. 18 (Return of amount and compensation)" in material
    assert "origin" not in material and "https://" not in material and "section_picker" not in material
    assert f"- {ICA}, s. 74" in material.split("NOT RETRIEVED")[1]
    assert {(m.act_name, m.section) for m in missing_leads(run)} == {(ICA, "74"), (ICA, "none given")}
    assert any("India Code did not answer" in n for n in source_notes(run))


@pytest.mark.usefixtures("nothing_added")
def test_the_text_budget_holds_for_many_sections(rera_plan):
    run = read_sections(rera_plan, "18", "19", "11", "13", "17")
    evidence = recorded_evidence(rera_plan, run.results)
    assert len(evidence) == 6 and 0 < sum(len(l.shown_text) for l in evidence) <= TEXT_BUDGET_CHARS
    assert evidence[0].names == {lookup_key(ICA, "74")}
