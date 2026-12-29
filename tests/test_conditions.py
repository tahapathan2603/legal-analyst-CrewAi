"""Phase 10.5: conditions and changeable figures. Every text and finding below was seen in a live run."""

import json

import pytest

from src.guardrails.conditions import changeable_figure, condition_clauses, missing_conditions
from src.guardrails.findings_review import _build_finding, passage_index, reasoning_notes
from src.schemas.research_findings import AnswerFinding, ResearcherAnswer
from tests.test_findings_review import Saved, codes

S18 = ("(1) Where, before the expiration of the prescribed period for a suit or application in respect of any property or right, an "
       "acknowledgment of liability in respect of such property or right has been made in writing signed by the party against whom such "
       "property or right is claimed, a fresh period of limitation shall be computed from the time when the acknowledgment was so signed.")
S19 = ("Where payment on account of a debt or of interest on a legacy is made before the expiration of the prescribed period by the person "
       "liable to pay the debt or legacy, a fresh period of limitation shall be computed from the time when the payment was made:\n"
       "Provided that, save in the case of payment of interest made before the 1st day of January, 1928, an acknowledgment of the payment "
       "appears in the handwriting of, or in a writing signed by, the person making the payment.")
S41 = ("Any person aggrieved by an order made by the District Commission may prefer an appeal against such order to the State Commission "
       "within a period of forty-five days from the date of the order, in such form and manner, as may be prescribed:\n"
       "Provided that the State Commission may entertain an appeal after the expiry of the said period of forty-five days, if it is "
       "satisfied that there was sufficient cause for not filing it within that period:\n"
       "Provided further that no appeal by a person, who is required to pay any amount in terms of an order of the District Commission, "
       "shall be entertained by the State Commission unless the appellant has deposited fifty per cent. of that amount.")
S34 = ("(1) Subject to the other provisions of this Act, the District Commission shall have jurisdiction to entertain complaints where the "
       "value of the goods or services paid as consideration does not exceed one crore rupees:\n"
       "Provided that where the Central Government deems it necessary so to do, it may prescribe such other value, as it deems fit.")


@pytest.mark.parametrize("said, text, missing", [
    ("An acknowledgment of liability in writing signed by the debtor restarts the limitation period.", S18, ["before the expiration"]),
    ("An acknowledgment signed before the period has expired restarts the limitation period.", S18, []),
    ("An acknowledgment made within the limitation period restarts it.", S18, []),
    # "provided" about the writing does not cover the time limit
    ("A payment restarts the limitation period, provided the payment is acknowledged in writing.", S19, ["before the expiration"]),
    ("A payment made before the period expires restarts it.", S19, ["Provided that, save"]),
    # the proviso repeats the words of the rule; only its own words count
    ("A person aggrieved by an order of the District Commission may appeal to the State Commission within forty\u2011five days, and must "
     "deposit fifty percent of any amount payable under the order.", S41, ["Provided that the State Commission"]),
    ("An appeal lies within 45 days, or later for sufficient cause, once fifty per cent of the amount is deposited.", S41, []),
    ("An appeal lies to the State Commission, also after the expiry of the period for sufficient cause, after a deposit of fifty per cent.", S41,
     ["within a period"]),
    # known limit: a paraphrase in other words is reported although it is right
    ("An appeal lies within 45 days, or later for sufficient cause, if part is paid first.", S41, ["Provided further that"]),
])
def test_each_condition_is_looked_for(said, text, missing):
    found = missing_conditions(said, text)
    assert len(found) == len(missing) and all(f.startswith(m) for f, m in zip(found, missing)), found


def test_a_condition_in_the_finding_next_to_it_is_not_missing(saved):
    """Q08 live: one finding gave the 45 days, the next the later appeal for sufficient cause."""
    days, late = "An appeal lies within forty-five days.", "A later appeal is allowed for sufficient cause."
    assert [c[:35] for c in missing_conditions(days, S41, [late])] == ["Provided further that no appeal by "]
    assert len(missing_conditions(days, S41)) == 2

    index = passage_index(saved.evidence())
    evidence_id = next(i for i, (_, p) in index.items() if "every month of delay" in p.text and "Provided that" in p.text)
    whole = "If the allottee does not intend to withdraw from the project, interest is paid for every month of delay till possession."
    part = "The promoter must return the amount received at the prescribed rate."
    def notes(*statements):
        review = saved.review({"question_results": [{"question_id": "Q1", "status": "answered", "gap_type": "none", "gap": None,
                              "findings": [{"statement": s, "evidence_ids": [evidence_id]} for s in statements]}]})
        return [codes(f.notes) for f in review.draft.question_results[0].findings]
    assert "condition_not_mentioned" in notes(part)[0]
    assert "condition_not_mentioned" not in notes(part, whole)[0]


def test_formulas_and_plain_text_are_not_conditions():
    assert condition_clauses(S34) == [S34[S34.index("Provided"):-1]]
    assert condition_clauses("Every complaint shall be accompanied with such fee as may be prescribed.") == []


@pytest.mark.parametrize("text, changeable", [
    (S34, True),
    ("The Central Government may, by notification, increase the amount specified in this section.", True),
    ("or such higher amount as may be notified", True),
    ("Every complaint shall be accompanied with such fee as may be prescribed.", False),  # no figure to go out of date
    ("The Court may order the payment to be made by instalments.", False),
    (S41, False),
])
def test_a_figure_the_government_may_change(text, changeable):
    assert bool(changeable_figure(text)) is changeable


@pytest.fixture(scope="module")
def saved():
    return Saved("q01")


def build(saved, **fields):
    index = passage_index(saved.evidence())
    evidence_id = next(i for i, (_, p) in index.items() if "entitled to claim the refund" in p.text)
    finding, reasons = _build_finding(AnswerFinding(evidence_ids=[evidence_id], **fields), index)
    assert reasons == []
    return finding


def test_the_models_conditions_are_shown_and_count_as_said(saved):
    statement = "The allottee may claim a refund with interest."
    bare = build(saved, statement=statement, conditions=[])
    full = build(saved, statement=statement, conditions=["interest at the rate as may be prescribed", " none "])
    assert bare.conditions == [] and full.conditions == ["interest at the rate as may be prescribed"]


def test_a_made_up_condition_is_flagged(saved):
    finding = build(saved, statement="The allottee may claim a refund.", conditions=["seller lives abroad"])
    assert "condition_not_in_passage" in codes(finding.notes)


def notes_for(statement, text, **more):
    from types import SimpleNamespace as N
    lookup = N(result=N(requested_section="19"), text_complete=True, omitted=(), passages=())
    return codes(reasoning_notes(statement, [(lookup, N(text=text, evidence_id="E1", part=""))], **more))


@pytest.mark.parametrize("statement, flagged", [
    ("There are no special limitation provisions for informal or undocumented loans.", True),  # q05 live, from one article
    ("Section 19 does not mention informal loans.", False),  # about the section itself, which was read
    ("No appeal lies from an order passed under a settlement by mediation.", False),  # the law says so
    ("Compensation is for the natural loss and does not include remote or indirect loss.", False),  # so does s. 73
])
def test_one_passage_cannot_show_what_the_law_lacks(statement, flagged):
    text = "19. For money payable for money lent. Three years. When the loan is made."
    assert ("absence_beyond_passages" in notes_for(statement, text)) is flagged


def test_a_condition_the_model_lists_counts_as_mentioned():
    text = "The buyer may reject the goods within thirty days of delivery."
    assert "condition_not_mentioned" in notes_for("The buyer may reject the goods.", text)
    assert "condition_not_mentioned" not in notes_for("The buyer may reject the goods.", text, conditions=["within thirty days of delivery"])


def test_one_crore_is_1_crore_and_formulas_are_dropped(saved):
    assert notes_for("The value may not exceed Rs 1 crore.", "does not exceed one crore rupees") == set()
    assert "number_not_in_passage" in notes_for("The value may not exceed Rs 1 crore.", "does not exceed fifty lakh rupees")
    assert build(saved, statement="A refund may be claimed as prescribed.", conditions=["Subject to the other provisions of the Act"]).conditions == []


def test_the_figure_warning_stays_even_if_the_finding_mentions_the_power():
    from types import SimpleNamespace as N
    lookup = N(result=N(requested_section="34"), text_complete=True, omitted=(), passages=())
    said = "The District Commission hears complaints up to one crore rupees, subject to any other value prescribed."
    assert codes(reasoning_notes(said, [(lookup, N(text=S34, evidence_id="E1", part=""))])) == {"figure_may_have_changed"}
    # "the prescribed period" is the one in the Act's own Schedule, not a detail left to rules
    assert codes(reasoning_notes("It restarts if signed before the period expires.", [(lookup, N(text=S18, evidence_id="E1", part=""))])) == set()


def test_the_model_must_give_conditions_but_older_answers_load():
    finding = ResearcherAnswer.model_json_schema()["$defs"]["AnswerFinding"]
    assert "conditions" in finding["required"]
    older = AnswerFinding.model_validate(json.loads('{"statement": "x", "evidence_ids": ["E1"]}'))
    assert older.conditions == []
