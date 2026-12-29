"""Phase 9: the three review layers, and the saved Phase 8 rejections replayed.

tests/fixtures/phase8/ holds the ten evaluation queries: plan, retrieval and every rejected answer with the old guardrail's reasons. Offline.
"""

import json
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from src.guardrails.absence_claims import absence_claims
from src.guardrails.findings_review import (
    INTERPRETATION_LIMIT,
    NOT_THE_LAWS_SILENCE,
    _with_opening_words,
    passage_index,
    report_outcome,
    reasoning_notes,
    review_answer,
)
from src.guardrails.research_findings import contradiction, find_evidence_problems, lookup_key, quote_problem
from src.schemas.research_findings import ResearcherAnswer
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.tasks.legal_research import TEXT_BUDGET_CHARS, missing_leads, provision_reports, recorded_evidence
from tests.acts import saved_retrieval
from tests.helpers import to_answer

ROOT = Path(__file__).resolve().parents[1]
PHASE8 = Path(__file__).parent / "fixtures" / "phase8"


class Saved:
    """One saved query, with the evidence exactly as a given attempt was shown it."""

    def __init__(self, name: str):
        self.data = json.loads((PHASE8 / f"{name}.json").read_text())
        self.plan = ResearchPlan.model_validate(self.data["plan"])
        self.run = saved_retrieval(self.data["retrieval"])

    def attempt(self, number: int) -> dict:
        return next(r for r in self.data["rejected"] if r["attempt"] == number)

    def evidence(self, budget: int = TEXT_BUDGET_CHARS):
        return recorded_evidence(self.plan, self.run.results, budget)

    def review(self, answer: dict, budget: int = TEXT_BUDGET_CHARS):
        evidence = self.evidence(budget)
        review = review_answer(ResearcherAnswer.model_validate(answer), self.plan, evidence, provision_reports(evidence, missing_leads(self.run)))
        assert find_evidence_problems(review.draft, self.plan, evidence) == []  # the second, strict check
        return review

    def replay(self, number: int):
        saved = self.attempt(number)
        evidence = self.evidence(saved["text_budget"])
        return self.review(to_answer(saved["rejected_output"], evidence), saved["text_budget"])


def answer_for(plan, **by_question) -> dict:
    """An answer: Q1=(status, [(statement, ids)], gap_type, gap); other questions unanswered."""
    results = []
    for q in plan.research_questions:
        status, found, gap_type, gap = by_question.get(q.question_id, ("unanswered", [], "needs_case_law", "Needs judgments."))
        results.append({"question_id": q.question_id, "status": status, "gap_type": gap_type, "gap": gap,
                        "findings": [{"statement": s, "evidence_ids": ids} for s, ids in found]})
    return {"question_results": results}


def codes(notes) -> set[str]:
    return {n.code for n in notes}


def question(review, qid):
    return next(q for q in review.draft.question_results if q.question_id == qid)


# --- The 23 saved rejection reasons ------------------------------------------------------

STITCHED = [("q01", 1, 2), ("q05_attempt2", 1, 2), ("q09", 1, 5)]


@pytest.mark.parametrize("name,attempt,count", STITCHED)
def test_stitched_quotes_are_still_refused(name, attempt, count):
    """9 of the 23 reasons were right: two fragments joined with '...'."""
    saved = Saved(name)
    evidence = {n: l for l in saved.evidence(saved.attempt(attempt)["text_budget"]) for n in l.names}
    refused = []
    for q in saved.attempt(attempt)["rejected_output"]["question_results"]:
        for f in q["findings"]:
            quote = f["supporting_excerpt"]
            if "..." in quote.strip(". ") or "…" in quote.strip("… "):
                problem = quote_problem(evidence[lookup_key(f["act_name"], f["section"])], quote)
                assert "does not appear in the retrieved text" in problem
                refused.append(quote)
    assert len(refused) == count


@pytest.mark.parametrize("name,attempt,questions", [
    ("q01", 3, {"Q1", "Q4"}), ("q01", 4, {"Q4"}), ("q03", 1, {"Q2"}), ("q03", 3, {"Q2"}), ("q07", 2, {"Q2"}),
    ("q05_attempt2", 2, {"Q1", "Q3", "Q4"}),
])
def test_wrongly_rejected_answers_now_keep_every_finding(name, attempt, questions):
    """True, properly limited statements ("s. 19(4) does not specify the rate"), and the
    one about text we had cut: all kept. The reader is told what was not seen."""
    saved = Saved(name)
    before = saved.attempt(attempt)["rejected_output"]["question_results"]
    review = saved.replay(attempt)
    assert review.withheld == [] and review.corrections == []
    for q in before:
        assert len(question(review, q["question_id"]).findings) == len(q["findings"])
    assert questions <= {q.question_id for q in review.draft.question_results}
    assert report_outcome(review) == "WARNING"


def test_source_typography_no_longer_fails_a_quote():
    """q03: Sale of Goods Act s. 13(2) prints "^1***" and ".repudiated"."""
    saved = Saved("q03")
    lookups = [l for l in saved.evidence() if ".repudiated" in (l.result.text or "")]
    passage = next(p for p in lookups[0].passages if ".repudiated" in p.text)
    clean = passage.text.replace(".repudiated", "repudiated").replace("^1***", "").replace("***", "")
    assert clean != passage.text and quote_problem(lookups[0], clean) is None
    assert quote_problem(lookups[0], clean.replace("repudiated", "rescinded")) is not None  # a changed word still fails


def test_an_ellipsis_is_forgiven_at_the_ends_only():
    s73 = next(l for l in Saved("q09").evidence() if l.result.requested_section == "73")
    text = "the party who suffers by such breach is entitled to receive, from the party who has broken the contract"
    assert quote_problem(s73, text + "...") is None and quote_problem(s73, "... " + text) is None
    assert quote_problem(s73, text.replace(" is entitled to receive,", " ...")) is not None
    assert quote_problem(s73, text.replace(" is entitled", " ... is entitled")) is not None  # even if nothing was left out


def test_q01_first_answer_keeps_its_good_findings():
    """Two stitched quotes threw away five good findings. Now only the two are withheld."""
    review = Saved("q01").replay(1)
    assert len(review.withheld) == 2 and all(w.question_id == "Q4" for w in review.withheld)
    assert sum(len(q.findings) for q in review.draft.question_results) == 5
    assert question(review, "Q4").status == "unanswered"
    assert review.corrections and all(c.startswith("Q4:") for c in review.corrections)  # worth one retry


# --- Layer A: integrity ----------------------------------------------------------------


@pytest.fixture
def q01():
    return Saved("q01")


def rera_19_4(saved) -> str:
    return next(p.evidence_id for l in saved.evidence() for p in l.passages if "entitled to claim the refund" in p.text)


def test_an_id_that_was_never_shown_is_refused(q01):
    good = rera_19_4(q01)
    review = q01.review(answer_for(q01.plan, Q1=("answered", [
        ("The allottee may claim a refund.", [good]), ("Refunds are paid within a week.", [good, "E777"]),
        ("No source.", [])], "none", None)))
    assert [f.statement for f in question(review, "Q1").findings] == ["The allottee may claim a refund."]
    assert ["E777" in w.reasons[0] for w in review.withheld] == [True, False]
    assert question(review, "Q1").status == "partially_answered"  # not "answered" any more


def test_a_finding_that_denies_what_an_unseen_part_says_is_withheld(q01):
    """The original false claim, as a finding: s. 19(4) grants a refund, but was not shown."""
    lookups = q01.evidence()
    s19 = next(l for l in lookups if l.result.requested_section == "19")
    kept = s19.result.text.split("\n(4)")[0]
    first = s19.passages[0]._replace(evidence_id="E900", text=kept)
    unseen = s19._replace(text_complete=False, shown_text=kept, shown_runs=(kept,), passages=(first,))
    evidence = [unseen if l is s19 else l for l in lookups]
    answer = answer_for(q01.plan, Q3=("answered", [("Section 19 contains no provision on refund.", ["E900"])], "none", None))
    review = review_answer(ResearcherAnswer.model_validate(answer), q01.plan, evidence, provision_reports(evidence, []))
    assert [w.question_id for w in review.withheld] == ["Q3"] and "was not shown mentions" in review.withheld[0].reasons[0]
    assert question(review, "Q3").findings == [] and report_outcome(review) == "REJECT"


def test_a_section_that_was_not_retrieved_supports_nothing():
    lookup = next(l for l in Saved("q04").evidence() if l.result.retrieval_status != "retrieved")
    forged = lookup._replace(shown_text="Text that was never retrieved from anywhere.")
    assert "was not retrieved" in quote_problem(forged, forged.shown_text)


def test_code_inserts_the_quote_and_the_record(q01):
    review = q01.review(answer_for(q01.plan, Q1=("answered", [("A refund may be claimed.", [f"[{rera_19_4(q01).lower()}]"])], "none", None)))
    [finding] = question(review, "Q1").findings
    lookup, passage = passage_index(q01.evidence())[rera_19_4(q01)]
    assert finding.supporting_excerpt == passage.text and finding.supporting_excerpt in lookup.result.text
    assert (finding.section, finding.source_part, finding.source_url) == ("19", "sub-section (4)", lookup.result.source_url)


def test_every_passage_is_an_unbroken_slice_of_its_section():
    for path in sorted(PHASE8.glob("*.json")):
        for budget in (3000, 6000, TEXT_BUDGET_CHARS):
            evidence = Saved(path.stem).evidence(budget)
            ids = [p.evidence_id for l in evidence for p in l.passages if p.evidence_id]
            assert ids == [f"E{n}" for n in range(1, len(ids) + 1)]
            for lookup in evidence:
                source = "\n".join(line for line in (lookup.result.text or "").split("\n") if line.strip())
                assert all(p.text in source for p in lookup.passages), path.stem


def test_a_false_no_refund_claim_is_refused_when_the_refund_clause_was_not_shown(q01):
    """The Phase 8 stage 3 mistake. s. 19 is cut so that sub-section (4) is unseen."""
    s19 = next(l for l in q01.evidence() if l.result.requested_section == "19")
    unseen = s19._replace(text_complete=False, shown_text=s19.result.text.split("\n(4)")[0])
    assert '"refund"' in contradiction("The retrieved provisions do not contain any clause on refund of the price.", [unseen])
    assert contradiction("Section 19 does not specify the procedure.", [unseen]) is None


def test_a_gap_that_denies_what_was_shown_is_replaced(q01):
    review = q01.review(answer_for(q01.plan, Q1=("unanswered", [], "not_in_text_shown",
                                                  "The retrieved provisions do not contain any clause on refund.")))
    q = question(review, "Q1")
    assert "absence_contradicted" in codes(q.notes)
    assert "do not contain" not in q.unanswered_reason  # the false sentence is not repeated as the reason
    assert rera_19_4(q01) in next(n.message for n in q.notes if n.code == "absence_contradicted") or "mentions" in q.notes[0].message


@pytest.mark.parametrize("sentence,missing,topic", [
    ("The retrieved provisions do not contain any clause on refund of consideration or interest for delay.", ("refund",), True),
    ("Section 73 and 74 do not address specific performance as a remedy.", ("specific", "performance"), True),
    ("The interest rate is not stated in the retrieved provision.", ("interest", "rate"), False),
    ("The provisions do not include sections specifying the monetary limits for filing a complaint.", ("monetary", "limits"), True),
])
def test_what_is_said_to_be_missing_is_read_out(sentence, missing, topic):
    [claim] = absence_claims(sentence)
    assert claim.missing[0] == missing and claim.topic is topic


# --- Layer B: reasoning ------------------------------------------------------------------


def notes_on(saved, statement, passage_text):
    evidence_id = next(p.evidence_id for l in saved.evidence() for p in l.passages if passage_text in p.text)
    review = saved.review(answer_for(saved.plan, Q1=("answered", [(statement, [evidence_id])], "none", None)))
    [finding] = question(review, "Q1").findings  # warned about, never withheld
    return codes(finding.notes)


def bare_notes(statement, text, **more):
    lookup = N(result=N(requested_section="19"), text_complete=True, omitted=(), passages=())
    return codes(reasoning_notes(statement, [(lookup, N(text=text, evidence_id="E1", part=""))], **more))


def test_a_number_the_passage_does_not_have_is_flagged(q01):
    refund = "entitled to claim the refund"
    assert "number_not_in_passage" in notes_on(q01, "The refund must be paid within forty-five days under section 19(4) as prescribed.", refund)
    assert "number_not_in_passage" not in notes_on(
        q01, "Under section 19(4) of the Real Estate (Regulation and Development) Act, 2016 a refund at the prescribed rate may be claimed.", refund)


def test_details_left_to_rules_are_flagged(q01):
    refund = "entitled to claim the refund"
    assert "left_to_rules" in notes_on(q01, "The allottee may claim a refund with interest.", refund)
    # Also if the finding says so: "at the prescribed rate" does not tell the reader the rate (Q02, live).
    assert "left_to_rules" in notes_on(q01, "The allottee may claim a refund with interest at the prescribed rate.", refund)


def test_a_cited_clause_brings_the_words_it_hangs_on():
    """Q07, live: the seller's charge on the property, quoted from "(b) where the ownership has passed",
    was read as the buyer's right. The sub-section opens "The seller is entitled"."""
    state = json.loads((ROOT / "evaluation_runs/phase10_ten_query/q07/attempt1/state.json").read_text())
    plan, run = ResearchPlan.model_validate(state["plan"]), RetrievalRun.model_validate(state["retrieval"])
    evidence = recorded_evidence(plan, run.results, state["findings_diagnostics"][-1]["text_budget"])
    index = passage_index(evidence)
    clause = next(i for i, (l, p) in index.items() if p.part == "clause (b) of sub-section (4)")
    opening = next(p for _, p in index.values() if p.text == "(4) The seller is entitled--")

    def finding(ids):
        answer = answer_for(plan, Q3=("answered", [("There is a charge on the property.", ids)], "none", None))
        review = review_answer(ResearcherAnswer.model_validate(answer), plan, evidence, provision_reports(evidence, missing_leads(run)))
        assert find_evidence_problems(review.draft, plan, evidence) == []  # exact text, like every quote
        return question(review, "Q3").findings[0]

    alone = finding([clause])
    assert [(p.part, p.text) for p in alone.further_passages] == [("opening words of sub-section (4)", "(4) The seller is entitled--")]
    assert alone.source_part == "clause (b) of sub-section (4)" and alone.evidence_ids == [clause]  # what the model cited
    assert [p.evidence_id for p in finding([clause, opening.evidence_id]).further_passages] == [opening.evidence_id]  # not twice


def test_the_opening_words_are_checked_too_when_findings_share_a_clause():
    """Findings on the same passage are checked again, with each other in view."""
    state = json.loads((ROOT / "evaluation_runs/phase10_ten_query/q07/attempt1/state.json").read_text())
    plan, run = ResearchPlan.model_validate(state["plan"]), RetrievalRun.model_validate(state["retrieval"])
    evidence = [l._replace(passages=tuple(
        p._replace(text="(4) Within ninety days the seller is entitled--") if p.text == "(4) The seller is entitled--" else p for p in l.passages))
        for l in recorded_evidence(plan, run.results, state["findings_diagnostics"][-1]["text_budget"])]
    clause = next(i for i, (_, p) in passage_index(evidence).items() if p.part == "clause (b) of sub-section (4)")
    answer = answer_for(plan, Q3=("answered", [("The seller has 90 days.", [clause]), ("There is a charge.", [clause])], "none", None))
    review = review_answer(ResearcherAnswer.model_validate(answer), plan, evidence, provision_reports(evidence, missing_leads(run)))
    assert "number_not_in_passage" not in codes(question(review, "Q3").findings[0].notes)


def test_the_opening_words_count_when_a_clause_is_checked():
    lookup = N(passages=(opening := N(part="opening words of sub-section (1)", text="(1) Subject to payment of the fee, the owner may--"),
                         clause := N(part="clause (a) of sub-section (1)", text="(a) enter the land;"),
                         other := N(part="opening words of sub-section (2)", text="(2) The tenant may--"),
                         whole := N(part="sub-section (3)", text="(3) Nothing else.")))
    assert _with_opening_words([(lookup, clause)]) == [(lookup, clause), (lookup, opening)]
    assert _with_opening_words([(lookup, whole)]) == [(lookup, whole)] and other.text  # no clause, nothing to add


@pytest.mark.parametrize("statement, text, flagged", [
    ("The buyer may treat the contract as void and claim a refund.", "the contract becomes voidable at the option of the promisee", True),  # Q07
    ("A dismissed person can obtain reinstatement or compensation.", "reinstatement or such other relief as it thinks fit", True),  # Q04
    ("The allottee may claim a refund.", "shall be liable on demand to return the amount received by him", False),  # RERA s. 18
    ("The buyer may claim a refund.", "to return to the complainant the price", False),
    ("Damages are measured by the loss.", "In estimating the loss or damage arising from a breach", False),  # Contract Act s. 73
    ("Interest is payable on the amount.", "with such simple interest as may be prescribed", False),
    ("The best interest of the child decides.", "the welfare of the minor shall be the paramount consideration", False),
    ("Specific performance may be ordered.", "the contract may be specifically enforced", False),
])
def test_a_remedy_the_passage_does_not_name_is_flagged(statement, text, flagged):
    assert ("remedy_not_in_passage" in bare_notes(statement, text)) is flagged


@pytest.mark.parametrize("statement, text, flagged", [
    ("An employee may apply to the Tribunal.", "a worker who is dismissed may make an application", True),  # Q04
    ("An employee may apply to the Tribunal.", "any workman may make an application", True),
    ("A worker may apply to the Tribunal.", "a worker who is dismissed may make an application", False),
    ("An employee may claim gratuity.", "Gratuity shall be payable to an employee", False),
    ("An employee is a worker here.", "\"worker\" includes an employee dismissed", False),
])
def test_employee_where_the_act_says_worker_is_flagged(statement, text, flagged):
    assert ("worker_not_employee" in bare_notes(statement, text)) is flagged


def test_a_dropped_condition_is_flagged():
    """q03 read Sale of Goods Act s. 13(2) without its condition."""
    saved = Saved("q03")
    passage = next(p for l in saved.evidence() for p in l.passages if p.evidence_id and "unless" in p.text)
    assert "condition_not_mentioned" in notes_on(saved, "The buyer may treat the breach as a breach of warranty.", passage.text)
    # an "unless" about something else is not enough: it must be this condition
    assert "condition_not_mentioned" in notes_on(saved, "The buyer may do so unless the contract says otherwise.", passage.text)
    assert "condition_not_mentioned" not in notes_on(
        saved, "An express warranty does not remove an implied one unless the two are inconsistent.", passage.text)


def test_known_limit_a_wrong_reading_of_the_right_passage_is_not_caught():
    """q02 misread Contract Act s. 74 (it caps compensation; it does not fix it). The quote
    is real, no word gives it away, and no rule here can tell. The report must say so.
    (Replayed on q01, whose saved retrieval holds s. 74.)"""
    saved = Saved("q01")
    evidence_id = next(p.evidence_id for l in saved.evidence() if l.result.requested_section == "74"
                       for p in l.passages if p.evidence_id)
    review = saved.review(answer_for(saved.plan, Q1=("answered", [
        ("The builder must always pay the full sum named in the contract as a penalty.", [evidence_id])], "none", None)))
    assert len(question(review, "Q1").findings) == 1 and review.withheld == []
    assert INTERPRETATION_LIMIT in review.draft.limitations


# --- Layer C: completeness ------------------------------------------------------------------


def test_status_follows_the_findings_that_survive(q01):
    good = [("A refund may be claimed at the prescribed rate.", [rera_19_4(q01)])]
    review = q01.review(answer_for(
        q01.plan, Q1=("answered", [], "none", None), Q2=("unanswered", good, "none", "Something."),
        Q3=("answered", good, "needs_facts", "The date of the agreement."), Q4=("answered", good, "none", "None")))
    assert [question(review, q).status for q in ("Q1", "Q2", "Q3", "Q4")] == [
        "unanswered", "partially_answered", "partially_answered", "answered"]
    assert all("status_corrected" in codes(question(review, q).notes) for q in ("Q1", "Q2", "Q3"))


def test_a_missing_question_is_added_and_asked_for_again(q01):
    data = answer_for(q01.plan)
    data["question_results"] = data["question_results"][1:] + [{**data["question_results"][0], "question_id": "Q99"}]
    review = q01.review(data)
    assert [q.question_id for q in review.draft.question_results] == [q.question_id for q in q01.plan.research_questions]
    assert question(review, "Q1").status == "unanswered" and any(c.startswith("Q1: no result") for c in review.corrections)
    assert any("Q99 is not a question of the plan" in p for p in review.problems)


def test_repeated_entries_are_joined_not_dropped(q01):
    finding = [("A refund may be claimed at the prescribed rate.", [rera_19_4(q01)])]
    data = answer_for(q01.plan, Q1=("answered", finding, "none", None))
    data["question_results"].append(answer_for(q01.plan, Q1=("answered", finding, "none", None))["question_results"][0])
    q = question(q01.review(data), "Q1")
    assert len(q.findings) == 2 and "duplicate_entries" in codes(q.notes)


def test_not_found_is_never_presented_as_no_right_exists(q01):
    review = q01.review(answer_for(q01.plan, Q1=("unanswered", [], "not_in_text_shown", "The time limit was not found")))
    assert question(review, "Q1").unanswered_reason == "The time limit was not found. " + NOT_THE_LAWS_SILENCE


def test_an_honest_empty_answer_is_a_result_not_a_rejection():
    """q10: nothing relevant was retrieved, and the answer said so."""
    saved = Saved("q10")
    review = saved.review(answer_for(saved.plan))
    assert review.usable and review.corrections == [] and report_outcome(review) == "WARNING"


def test_unseen_parts_are_named_in_the_limitations(q01):
    limits = q01.review(answer_for(q01.plan)).draft.limitations
    partial = [l for l in q01.evidence() if l.shown_text and not l.text_complete]
    assert partial and all(any(l.label in text and "Not reviewed" in text for text in limits) for l in partial)


# --- Evidence the old limits lost --------------------------------------------------------------


@pytest.mark.parametrize("name,section,words", [
    ("q01", "19", "entitled to claim the refund"),
    ("q03", "39", "to return to the complainant the price"),
])
def test_key_text_is_shown(name, section, words):
    shown = [l.shown_text for l in Saved(name).evidence() if l.result.requested_section.startswith(section)]
    assert any(words in text for text in shown)


# --- The second check on the assembled report ------------------------------------------------


def test_a_report_assembled_wrongly_is_never_returned(monkeypatch):
    """If the review itself had a defect and let a changed quote through, the strict
    check on the finished report stops it."""
    from src.agents.legal_researcher import create_legal_researcher
    from src.tasks import legal_research
    from tests.test_legal_researcher import ScriptedLLM

    saved = Saved("q01")
    first = saved.evidence()[0].passages[0].evidence_id
    answer = answer_for(saved.plan, Q3=("answered", [("The promoter is liable.", [first])], "none", None))
    real = legal_research.review_answer

    def tampering(*args):
        review = real(*args)
        finding = question(review, "Q3").findings[0]
        finding.supporting_excerpt = finding.supporting_excerpt.replace("promoter", "allottee")
        return review

    def research():
        agent = create_legal_researcher(llm=ScriptedLLM(["Final Answer: " + json.dumps(answer)]))
        return legal_research.run_legal_research(agent, saved.plan, saved.run)

    assert research().findings.outcome == "WARNING"
    monkeypatch.setattr(legal_research, "review_answer", tampering)
    with pytest.raises(legal_research.ReportIntegrityError, match="does not appear in the retrieved text"):
        research()
