"""What the live test of a loan file exposed (30 December 2026), with a made-up file of the same build
(tests/document_samples.py, loan_file): an agreement, its schedule as a form, and three attached documents."""

import json

import pytest

from src.config.llm_errors import LLMCallBudget, LLMStopped
from src.flows.document_understanding_flow import MAX_PARTS, SUMMARY_CALLS, DocumentUnderstandingFlow
from src.schemas.understanding_answers import ClassificationAnswer, PartyAnswer, SentenceAnswer
from src.understanding.assemble import Notes, accept_classification, document_at, possible_documents
from src.understanding.patterns import normalised
from src.understanding.profiles import PROFILES, names_a_document, opposed
from src.understanding.reading import readable_blocks, split_parts
from src.understanding.sources import Sources
from src.understanding.wording import category_of, certainty_of, kind_of
from tests.document_samples import loan_file, rent_agreement
from tests.test_document_understanding import EMPTY, NO_OVERVIEW, START, codes, refused, rent_facts, run, withheld
from tests.understanding_samples import at, classified, extracted, part, pdf

ATTACHED = (("surrender letter", "VEHICLE SURRENDER LETTER"), ("power of attorney", "IRREVOCABLE POWER"), ("insurance enrolment form", "Enrollment Form"))
SLOW_DOWN = '{"error": {"message": "Rate limit reached on tokens per minute (TPM). Please try again in 1s.", "code": "rate_limit_exceeded"}}'
WRONG_WORD = ('{"error": {"message": "Generated JSON does not match the expected schema. Please adjust your prompt. Errors: jsonschema: '
              "'/parties/0/kind' does not validate: value must be one of 'individual', 'company'\", \"code\": \"json_validate_failed\"}}")


def loan_type(attached=ATTACHED, **more):
    return classified("agreement", "loan agreement", "LOAN AGREEMENT", sub_documents=lambda p: [
        {"document_type": kind, "first_block_id": at(p, words)} for kind, words in attached], **more)


@pytest.fixture(scope="module")
def loan():
    return extracted(loan_file())


def read(document, *answers, start=None):
    """The parts are answered in order; what is left of them is answered with nothing."""
    n = len(split_parts(document, breaks=[i for i, _ in possible_documents(document)])) if start is None else len(split_parts(document))
    flow, llm = run(document, [start or loan_type(), *answers, *[EMPTY] * (n - len(answers)), NO_OVERVIEW, NO_OVERVIEW])
    return flow.state.understanding, llm


# --- One wrong word does not cost the answer -------------------------------------------------------------------

@pytest.mark.parametrize("said, meant", [("organisation", "company"), ("Person", "individual"), ("government_body", "government"), ("NBFC", "company"),
                                         ("company", "company"), ("the moon", "unknown"), ("", "unknown"), (None, "unknown")])
def test_the_word_that_is_meant(said, meant):
    assert kind_of(said) == meant


def test_other_words_for_type_and_certainty():
    assert (category_of("Contract"), category_of("letter"), category_of("poem")) == ("agreement", "correspondence", "unknown")
    assert (certainty_of("High"), certainty_of("probable"), certainty_of("hm")) == ("clear", "likely", "unclear")


def test_a_company_called_organisation_is_accepted():
    u = rent_facts(parties=[("Asha Example", "person", ["landlord"], "This Agreement is made")], names=[("place", "Example Heights, Pune"), ("weather", "Asha Example")])
    assert u.parties[0].kind == "individual"
    assert ("address", "Example Heights, Pune") in {(e.entity_type, e.value) for e in u.entities}


def test_a_name_of_no_known_kind_is_withheld_and_a_law_is_left_to_the_code():
    u = rent_facts(names=[("weather", "Example Heights, Pune")])
    assert "name" in withheld(u)
    law = extracted(pdf("RENT AGREEMENT\nAny dispute is decided under the Arbitration and Conciliation Act, 1996."))
    u = run(law, [START, part(names=[("government", "Arbitration and Conciliation Act, 1996")]), NO_OVERVIEW, NO_OVERVIEW])[0].state.understanding
    assert {e.entity_type for e in u.entities if "Arbitration" in e.value} == {"legal_reference"}


def test_an_answer_refused_for_one_entry_is_asked_for_again_whole():
    flow, llm = run(extracted(rent_agreement()), [START, refused(400, WRONG_WORD), part(facts=[("security_deposit", "Rs. 1,50,000", "Deposit\" means")]),
                                                  NO_OVERVIEW, NO_OVERVIEW])
    assert "/parties/0/kind" in llm.prompts[2] and "Either party" in llm.prompts[2]  # the reason, and the whole part again
    assert [f.field for f in flow.state.understanding.facts] == ["security_deposit"]


# --- The limit on requests ---------------------------------------------------------------------------------------------

def slow_then_answer(times: int):
    left = [times]

    def request():
        if left[0]:
            left[0] -= 1
            raise refused(429, SLOW_DOWN)
        return "answer"
    return request


def test_being_told_to_slow_down_uses_up_no_request(monkeypatch):
    monkeypatch.setattr("src.config.llm_errors.time.sleep", lambda s: None)
    calls = LLMCallBudget(max_calls=2, count_refused=False)
    assert [calls.run("a", slow_then_answer(2)), calls.run("b", slow_then_answer(2))] == ["answer", "answer"]
    assert (calls.used, calls.sent) == (2, 6)
    with pytest.raises(LLMStopped) as stopped:
        calls.run("c", slow_then_answer(0))
    assert stopped.value.failure.kind == "limit_reached"


def test_the_research_engine_counts_them_as_before(monkeypatch):
    monkeypatch.setattr("src.config.llm_errors.time.sleep", lambda s: None)
    calls = LLMCallBudget(max_calls=2)
    with pytest.raises(LLMStopped):
        calls.run("a", slow_then_answer(2))


def test_being_told_to_slow_down_still_has_an_end(monkeypatch):
    monkeypatch.setattr("src.config.llm_errors.time.sleep", lambda s: None)
    calls = LLMCallBudget(max_calls=2, count_refused=False)
    with pytest.raises(LLMStopped) as stopped:
        calls.run("a", slow_then_answer(99))
    assert stopped.value.failure.kind == "rate_limited" and calls.sent == 3


def test_the_flow_counts_only_what_was_answered(monkeypatch):
    monkeypatch.setattr("src.config.llm_errors.time.sleep", lambda s: None)
    slow = refused(429, SLOW_DOWN)
    flow, llm = run(extracted(rent_agreement()), [slow, slow, START, slow, EMPTY, NO_OVERVIEW, slow, NO_OVERVIEW])
    assert len(llm.prompts) == 8 and flow.calls.used == 4


def test_the_summary_has_requests_of_its_own(monkeypatch):
    """The parts used up everything they may; the summary is still asked for."""
    real = DocumentUnderstandingFlow._read

    def reads_and_uses_up_the_rest(self, *args, **more):
        real(self, *args, **more)
        self.calls.max_calls = self.calls.used

    monkeypatch.setattr(DocumentUnderstandingFlow, "_read", reads_and_uses_up_the_rest)
    flow, llm = run(extracted(rent_agreement()), [START, EMPTY, NO_OVERVIEW, NO_OVERVIEW])
    assert len(llm.prompts) == 4 and SUMMARY_CALLS >= 2 and not any("No summary" in p for p in flow.state.problems)


# --- What the model sees --------------------------------------------------------------------------------------------------

def test_a_label_and_its_value_are_shown_together(loan):
    text = "\n".join(p.text for p in split_parts(loan))
    assert "Annual Interest Rate | 12 % per annum" in text and "Flat Interest Rate | 11.99 % per annum" in text
    assert "|" not in "\n".join(b.text for b in loan.blocks if not b.table)  # only what the model sees


def test_the_marks_are_explained(loan):
    _, llm = read(loan)
    assert "☑ is ticked" in llm.prompts[1] and "never report that something is missing" in llm.prompts[1]


# --- Several documents in one file ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("title, is_one", [
    ("VEHICLE SURRENDER LETTER", True), ("IRREVOCABLE POWER OF ATTORNEY", True), ("Membership Form cum Declaration of Good Health", True),
    ("SCHEDULE I TO THE LOAN AGREEMENT", False), ("14. POLICY", False), ("Annexure A - Form of Notice", False), ("Interest", False), ("application of the policy, which cannot be", False),
    ("The Borrower shall send a notice in this form.", False)])
def test_titles_of_documents(title, is_one):
    assert names_a_document(title) is is_one


def test_documents_are_found_at_the_top_of_a_page(loan):
    assert [title for _, title in possible_documents(loan)] == ["VEHICLE SURRENDER LETTER", "IRREVOCABLE POWER OF ATTORNEY", "Enrollment Form - Income Protect"]
    assert possible_documents(extracted(rent_agreement())) == []


def test_the_model_is_asked_about_them_and_they_are_listed(loan):
    u, llm = read(loan)
    assert "These headings stand at the top of a page" in llm.prompts[0] and "VEHICLE SURRENDER LETTER" in llm.prompts[0].split("These headings")[1]
    assert u.classification.category == "agreement" and u.classification.profile == "loan_agreement"
    assert [p.document_type for p in u.classification.parts] == [kind for kind, _ in ATTACHED] and "second_document" not in codes(u)


def test_each_is_read_for_what_it_is(loan):
    _, llm = read(loan)
    power = next(p for p in llm.prompts[1:] if "IRREVOCABLE POWER" in p.split("<document>")[1])
    assert "another document in the same file: power of attorney" in power and "- powers: " in power and "- interest_rate: " not in power
    assert "another document" not in llm.prompts[1] and "- interest_rate: " in llm.prompts[1]


def test_a_schedule_is_not_an_attached_document_and_an_unconfirmed_one_is_mentioned(loan):
    u, _ = read(loan, start=loan_type((("schedule", "Effective Date"),)))
    assert u.classification.parts == [] and "second_document" in codes(u)
    assert any("VEHICLE SURRENDER LETTER" in w.message for w in u.warnings if w.code == "second_document")


def test_a_title_behind_a_cover_page_is_the_main_documents_own():
    document = extracted(pdf("\n".join(f"{n}. This line of the stamp paper says nothing." for n in range(1, 10)),
                             "LOAN AGREEMENT\nThis Agreement is made between Example Credit Limited, the Lender, and Vikram Sample, the Borrower."))
    assert [title for _, title in possible_documents(document)] == ["LOAN AGREEMENT"]
    u = run(document, [loan_type((("loan agreement", "LOAN AGREEMENT"),)), EMPTY, NO_OVERVIEW, NO_OVERVIEW])[0].state.understanding
    assert u.classification.parts == [] and "second_document" not in codes(u)


def test_nothing_is_missing_from_a_form_there_is_no_list_for(loan):
    u, _ = read(loan)
    of = {m.document_type for m in u.missing}
    assert None in of and "power of attorney" in of and "surrender letter" not in of and "insurance enrolment form" not in of


def test_values_of_different_documents_do_not_contradict_each_other(loan):
    sources = Sources(loan)
    shown = [b.block_id for b in readable_blocks(loan)]
    starts = {title: i for i, title in possible_documents(loan)}
    answer = json.loads(loan_type()("<document>" + "\n".join(p.text for p in split_parts(loan)) + "</document>"))
    c, problems = accept_classification(ClassificationAnswer(**answer), sources, [])
    assert not problems and document_at(c, shown[0], sources) is None
    assert document_at(c, starts["IRREVOCABLE POWER OF ATTORNEY"], sources).document_type == "power of attorney"


def test_headings_of_the_parts_left_out_are_named():
    text = "LOAN AGREEMENT\n" + "\n".join(f"{n}. {name}\n" + "The Borrower shall keep to this clause in every respect. " * 90 for n, name in enumerate(
        ("Interest", "Security", "Insurance", "Records"), 1))
    document = extracted(pdf(text))
    flow, _ = run(document, [classified("agreement", "loan agreement", "LOAN AGREEMENT"), EMPTY, EMPTY, NO_OVERVIEW, NO_OVERVIEW], max_parts=2)
    limit = next(p for p in flow.state.problems if "Not read" in p)
    assert "3. Insurance" in limit and "1. Interest" not in limit and MAX_PARTS == 16


# --- Which value, which party, which clause ---------------------------------------------------------------------------------------

def test_two_rates_keep_their_labels(loan):
    schedule = part(facts=[("interest_rate", "12 % per annum", "Annual Interest"), ("interest_rate", "11.99 % per annum", "Flat Interest"),
                           ("repayment_schedule", "24", "Loan Tenor")])
    n = len(split_parts(loan, breaks=[i for i, _ in possible_documents(loan)]))
    seen = []

    def see(prompt):
        seen.append(prompt)
        return NO_OVERVIEW(prompt)

    flow, _ = run(loan, [loan_type(), schedule, *[EMPTY] * (n - 1), see, see])
    u = flow.state.understanding
    assert [f.line for f in u.facts_about("interest_rate")] == ["f) Annual Interest Rate | 12 % per annum", "g) Flat Interest Rate | 11.99 % per annum"]
    message = next(w.message for w in u.warnings if w.code == "several_values")
    assert "Annual Interest Rate" in message and "Flat Interest Rate" in message
    assert "interest_rate: f) Annual Interest Rate | 12 % per annum" in seen[0]


def test_a_right_given_to_the_wrong_party_is_replaced_by_the_clause(loan):
    said = "The Borrower may take possession of the Vehicle in case of default and enter the premises where it is parked"
    u, _ = read(loan, EMPTY, EMPTY, part(facts=[("powers", said, "2. To take possession")]))
    fact = next(f for f in u.facts if f.field == "powers")
    assert "Borrower" not in fact.value and fact.value.startswith("2. To take possession") and fact.basis == "stated" and "own_words_shown" in codes(u)


def test_the_lead_in_of_a_list_counts_as_part_of_its_items(loan):
    said = "The Lender may take possession of the Vehicle in case of default and enter the premises where it is parked"
    u, _ = read(loan, EMPTY, EMPTY, part(facts=[("powers", said, "2. To take possession")]))
    assert next(f for f in u.facts if f.field == "powers").value == said and "own_words_shown" not in codes(u)


def test_the_clause_that_fits_far_better_is_cited(loan):
    said = "The Lender may take possession of the Vehicle in case of default and enter the premises where it is parked"
    u, _ = read(loan, EMPTY, EMPTY, part(facts=[("powers", said, "3. To transfer")]))
    fact = next(f for f in u.facts if f.field == "powers")
    assert fact.sources[0].quote.startswith("2. To take possession") and len(fact.sources) == 1


def test_a_summary_sentence_about_the_wrong_side_is_withheld(loan):
    sources = Sources(loan)
    c, _ = accept_classification(ClassificationAnswer(
        category="agreement", document_type="loan agreement", certainty="clear", evidence=[], reasoning="", alternatives=[], sub_documents=[]), sources, [])
    notes, shown = Notes(sources, c), list(sources.blocks)
    block = next(i for i in shown if "whole Loan payable" in sources.texts[i])
    assert notes.statement("summary", "The Lender may demand the whole Loan at once.", [block], shown)
    assert notes.statement("summary", "The Borrower may demand the whole Loan at once.", [block], shown) is None
    amount = next(i for i in shown if "Loan Amount" in sources.texts[i])
    assert notes.statement("summary", "The Lender lends the Borrower up to Rs. 54000.", [amount], shown)  # a bare row names nobody


def test_a_guessed_role_is_not_passed_on_and_does_not_stand_against_a_stated_one(loan):
    first = part([("Example Credit Private Limited", "company", ["lender", "surety"], "This Agreement is made"), (None, "unknown", ["guarantor"], "This Agreement is made")])
    u, llm = read(loan, first, part([("Example Credit Private Limited", "company", ["guarantor"], "To, Example")]))
    later = llm.prompts[2]
    assert "Example Credit Private Limited (lender)" in later and "surety" not in later
    assert "guarantor" not in {r.role for p in u.parties if p.name for r in p.roles} and "role" in withheld(u)
    assert "unnamed_party" in codes(u)


def test_opposed_roles():
    assert opposed("lender", "co-borrower") and opposed("guarantor", "lender") and not opposed("borrower", "co-borrower")


def test_a_party_repeated_without_a_place_is_not_an_error(loan):
    lender = ("Example Credit Private Limited", "company", ["lender"])
    u, _ = read(loan, part([(*lender, "This Agreement is made")]), part([(*lender, "no such words")]), part([(*lender, "To appear")]))
    assert len(u.parties) == 1 and "party" not in withheld(u)


# --- Boxes to tick -----------------------------------------------------------------------------------------------------------------------

def test_a_ticked_box_is_an_answer_and_an_empty_one_is_not(loan):
    form = part(facts=[("occupation", "Self Employed", "Occupation"), ("medication", "No", "medication"), ("on_medication", "takes none", "medication"),
                       ("loan_tenure", "24 years", "Loan Tenure")])
    u, _ = read(loan, EMPTY, EMPTY, EMPTY, form)
    assert {f.field: f.value for f in u.facts} == {"occupation": "Self Employed", "loan_tenure": "24 years"}
    assert [w.reason for w in u.withheld if w.kind == "fact"] == ["the box beside it is not ticked, or could not be read"] * 2


def test_a_box_may_stand_behind_its_word():
    document = extracted(pdf("ENROLMENT FORM\nDo you smoke? Yes or No"))
    sources = Sources(document)
    block = next(i for i, t in sources.texts.items() if "smoke" in t)
    sources.texts[block] = "Do you smoke? Yes ☐ No ☑"
    assert sources.not_ticked("Yes", [block]) and not sources.not_ticked("No", [block])
    sources.texts[block] = "Do you smoke? ☐ Yes ☑ No"
    assert sources.not_ticked("Yes", [block]) and not sources.not_ticked("No", [block])


# --- "Unclear" ----------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, kept", [
    ("The amount of the prepayment charge is not specified in this excerpt.", False), ("The text does not define \"Event of Default\".", False),
    ("If an instalment is not paid when due, the Lender may by written notice declare the whole Loan payable at once.", False),
    ("The chassis number is left blank.", True), ("Two different interest rates are given, 12 % and 11.99 %.", True),
    ("Clause 1 and clause 3 contradict each other, and which applies is not stated.", True)])
def test_only_what_the_document_leaves_open_is_unclear(loan, text, kept):
    sources = Sources(loan)
    shown = list(sources.blocks)
    notes = Notes(sources, None)
    assert (notes._not_unclear(SentenceAnswer(text=text, block_ids=shown[:1]), shown) is None) is kept


def test_noise_in_unclear_is_no_reason_to_ask_again(loan):
    noise = part(unclear=[("The rate is not specified in this excerpt.", "This Agreement is made")] * 3)
    u, llm = read(loan, noise)
    assert u.uncertainties == [] and withheld(u).count("uncertainty") == 3 and sum("refused for these reasons" in p for p in llm.prompts) == 1  # the summary's


def test_a_loan_is_asked_for_prepayment_charges_and_instalments():
    assert {"prepayment", "charges", "instalment_amount"} <= set(PROFILES["loan_agreement"].fields)



# --- What the second live run showed: checks that were too strict, and one that was missing -----------------------------------

def loan_notes(loan, *parties):
    sources = Sources(loan)
    notes, shown = Notes(sources, accept_classification(ClassificationAnswer(
        category="agreement", document_type="loan agreement", certainty="clear", evidence=[], reasoning="", alternatives=[], sub_documents=[]), sources, [])[0]), list(sources.blocks)
    for name, role, words in parties:
        notes._party(PartyAnswer(name=name, kind="unknown", roles=[role], block_ids=[holding(sources, words)]), shown)
    return notes, shown


def holding(sources, words):
    return next(i for i, t in sources.texts.items() if words in t)


def test_a_place_the_sources_do_not_name_is_not_accepted_in_a_summary(loan):
    notes, shown = loan_notes(loan)
    date = holding(notes.sources, "Effective Date")
    assert notes.statement("event", "The agreement took effect on 31-05-2023 in Pune.", [date], shown) is None  # Pune stands elsewhere
    assert notes.statement("event", "The agreement took effect on 31-05-2023.", [date], shown)


def test_a_block_that_names_the_borrower_speaks_of_the_borrower(loan):
    said = "The Borrower is Vikram Sample and the Lender is Example Credit Private Limited."
    cited = ["a) Borrower", "To, Example Credit"]
    notes, shown = loan_notes(loan, ("Vikram Sample", "borrower", "This Agreement is made"))
    signed = holding(notes.sources, "eSigned by Vikram")
    lender = holding(notes.sources, "declare the whole Loan")
    assert notes.sources.another_party("The Borrower signed.", [signed, lender], ["borrower"]) is None
    assert notes.statement("summary", said, [holding(notes.sources, w) for w in cited], shown)


def test_a_sentence_without_a_source_is_placed_only_where_it_clearly_belongs(loan):
    sources = Sources(loan)
    shown = list(sources.blocks)
    placed = sources.support("Disputes are decided by a sole arbitrator appointed by the Lender; courts of Pune have jurisdiction", [], shown)
    assert placed.problem is None and placed.block_ids == [holding(sources, "sole arbitrator")]
    assert sources.support("The Borrower must insure the Vehicle against theft and fire every year", [], shown).problem


def test_a_clause_with_titles_to_tick_is_still_a_clause():
    document = extracted(pdf("CLAIM FORM\nI Mr or Mrs assign the claim amount payable in the event of death or surgery to the lending company."))
    sources = Sources(document)
    block = holding(sources, "claim amount")
    sources.texts[block] = "I ☐ Mr. ☐ Mrs. assign the claim amount payable in the event of death or surgery to the lending company."
    assert not sources.only_empty_boxes("assign claim amount payable on death or surgery to the lending company", [block])
    assert sources.only_empty_boxes("has no claim", [block])


def test_a_value_that_only_says_it_is_not_given_is_no_fact(loan):
    u, _ = read(loan, part(facts=[("guarantor", "Guarantor (name not specified in this part)", "within named Guarantor")]))
    assert u.facts == [] and "blank" in next(m.explanation for m in u.missing if m.field == "guarantor")


def test_a_row_is_shown_only_where_it_labels_the_value(loan):
    sources = Sources(loan)
    block = holding(sources, "Loan Amount")
    assert sources.line("Rs. 54000", block) == "b) Loan Amount | Up to and not exceeding Rs. 54000" and sources.line("Loan Amount", block) is None


def test_a_date_with_a_space_before_the_comma_is_a_date():
    assert normalised("31 day of May , 2023") == "2023-05-31"


def test_several_charges_are_not_a_contradiction(loan):
    u, _ = read(loan, part(facts=[("charges", "Rs. 54000", "Loan Amount"), ("charges", "5%", "prepay the Loan")]))
    assert len(u.facts_about("charges")) == 2 and "several_values" not in codes(u)
