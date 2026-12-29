"""How a section came to be read is explained by code, from its origin, never by the model. Offline."""

import json

import pytest

from src.guardrails.research_findings import attach_provenance
from src.schemas.research_findings import ProvisionReport, ProvisionResult, ResearchFindingsDraft
from src.schemas.retrieval import PROVENANCE_EXPLANATIONS
from tests.acts import ICA, RERA, S18_URL, S73_URL, lead, make_flow, provision, rera_findings, with_leads
from tests.helpers import scripted_answer


def result(**kw) -> ProvisionResult:
    return ProvisionResult(act_name=ICA, section="73", retrieval_status="retrieved", text_complete=True,
                           verification_status="unverified", source_url="u", section_title="t", from_plan=True, **kw)


@pytest.mark.parametrize("origin, explanation", [
    ("user_explicit", "Explicitly identified in the user's query."),
    ("section_picker", "Chosen by the model from the Act's own list of sections."),
    ("word_match", "Taken from the Act's own list of sections because it shares words with the question."),
])
def test_explanation_follows_origin(origin, explanation):
    assert result(origin=origin).provenance == explanation == PROVENANCE_EXPLANATIONS[origin]


def test_origin_and_explanation_cannot_contradict():
    p = result(origin="user_explicit", provenance=PROVENANCE_EXPLANATIONS["section_picker"])  # ignored
    assert p.provenance == PROVENANCE_EXPLANATIONS["user_explicit"]
    with pytest.raises(AttributeError):
        p.provenance = "something else"
    p.origin = "word_match"
    assert p.model_dump()["provenance"] == PROVENANCE_EXPLANATIONS["word_match"]


def test_the_model_has_no_field_to_explain_provenance_in():
    assert not {"note", "origin", "provenance", "from_plan"} & set(ProvisionReport.model_fields)
    schema = json.dumps(ResearchFindingsDraft.model_json_schema())
    assert not any(f'"{name}"' in schema for name in ("note", "origin", "provenance", "from_plan"))


def test_an_act_and_an_unknown_section_get_their_own_origin(rera_plan):
    data = rera_findings([provision(RERA, "none given", None, None, status="not_attempted"),
                          provision(RERA, "61", None, None, status="not_attempted")])
    origins = {p.section: (p.origin, p.from_plan) for p in attach_provenance(ResearchFindingsDraft.model_validate(data), rera_plan).provisions}
    assert origins["none given"] == ("plan_lead", True) and origins["61"] == ("other", False)


@pytest.mark.usefixtures("nothing_added")
def test_the_flow_explains_every_origin_correctly_despite_the_model(rera_plan):
    """Phase 8: the model wrote "India Code search found it" for the user's own s. 73."""
    plan = with_leads(rera_plan, [lead(), lead(ICA, "73"), lead(ICA, "74", origin="analyst_suggestion")])
    reply = rera_findings()
    for p in reply["provisions"]:
        p["note"] = p["provenance"] = "India Code search found it."
        p["origin"] = "plan_lead"
    flow, llm = make_flow([plan, scripted_answer(reply)], read=("18",))
    findings = flow.kickoff(inputs={"query": plan.original_query})
    got = {p.section: p for p in findings.provisions}
    # s. 74 was only the analyst's suggestion: not chosen, so not read and not reported
    assert {s: (p.origin, p.from_plan, p.source_url) for s, p in got.items()} == {
        "73": ("user_explicit", True, S73_URL), "18": ("section_picker", False, S18_URL)}
    assert all(p.provenance == PROVENANCE_EXPLANATIONS[p.origin] and p.verification_status == "unverified" for p in got.values())
    assert "India Code search found it" not in findings.model_dump_json()
    # The researcher is not told about origins; the diagnostics have the same ones.
    assert "origin" not in llm.prompts[-1].split("RETRIEVED TEXT:")[1].split("Rules:")[0]
    assert {e.section: e.origin for e in flow.state.findings_diagnostics[0].evidence} == {s: p.origin for s, p in got.items()}
