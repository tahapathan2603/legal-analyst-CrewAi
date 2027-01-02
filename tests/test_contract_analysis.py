"""Phase 4 offline: made-up contracts, and answers written by hand instead of a model. Tested is the
program: no clause is skipped silently, a sentence with a wrong figure, party or clause is refused,
and amounts, dates and totals are what the clause says. Whether a real model reads well is measured
live (docs/phase-4-contract-analysis.md)."""

import json
import re

import pytest

import scripts.analyse_contract as script
from src.agents.contract_analyst import ANSWER_RESERVE, create_contract_analyst
from src.analysis.engine import analyse_contract, clause_number, copied, kind_of, lost_condition, party_doubts
from src.analysis.passages import PASSAGE_TOKENS, batches, passages
from src.analysis.values import amounts_in, frequency_of, pays, time_limit
from src.provisions.engine import identify_provisions
from src.schemas.contract_analysis import ContractAnalysis, SummaryAnswer
from src.tasks.contract_analysis import SUMMARY_TOKENS, choose_summary_task, read_clauses_task
from src.tasks.document_understanding import request_tokens
from tests.document_samples import judgment, rent_agreement
from tests.provision_samples import supply_agreement
from tests.test_document_understanding import DAY_USED_UP, refused
from tests.test_legal_researcher import ScriptedLLM
from tests.understanding_samples import extracted, pdf

PAY = ("2.1 The Client", "Client", "The Client must pay half of the price within ten days of signing.")
LEAVE = ("4.1 Either party", "Either party", "Either party may terminate this Agreement by thirty days' notice.")
SECRET = ("5.1 The Contractor", "Contractor", "The Contractor must keep the Client's drawings secret.")
LATE = ("2.2 A payment", None, "A payment that is late must carry interest at 10 per cent a year.")


def says(*items, nothing=True, notes=(), chosen=None):
    """items: (words of the clause, who, sentence, other parts of the answer). The other clauses say nothing, or are left out.
    `chosen`: the answer about the summary, section and ids; otherwise the first finding is the main duty."""
    def reply(prompt: str) -> str:
        if "Choose what belongs" in prompt:
            empty = {k: [] for k in ("duration", "rights_and_obligations", "money", "deadlines", "termination", "conditions")}
            return json.dumps(empty | (chosen or {"rights_and_obligations": re.findall(r"^\[(F\d+)\]", prompt, re.MULTILINE)[:1]}))
        lines = re.findall(r"^\[(P\d+)\](.*)$", prompt, re.MULTILINE)

        def at(words):
            return next((i for i, line in lines if words in line), None)
        empty = {"to": None, "conditions": [], "exceptions": [], "time": None, "runs_from": None}
        found = [empty | {"clause": at(w), "who": who, "sentence": s} | (more[0] if more else {}) for w, who, s, *more in items if at(w)]
        return json.dumps({"findings": found, "notes": [{"hard_words": [], "unclear": None} | n | {"clause": at(n["clause"])} for n in notes if at(n["clause"])],
                           "nothing": [i for i, _ in lines if i not in {f["clause"] for f in found}] if nothing else []})
    return reply


def analysed(data, *replies, differs=(), **more):
    document = extracted(data)
    llm = ScriptedLLM(list(replies), differs=differs)
    return analyse_contract(document, identify_provisions(document), llm=llm, **more), llm


def supply(*items, **more):
    options = {k: more.pop(k) for k in ("notes", "chosen") if k in more}
    return analysed(supply_agreement(), *[says(*items, **options)] * 4, **more)


def contract(*clauses, **more):
    """((clause, who, sentence, parts), ...): a contract with just these clauses, numbered from 1."""
    items = [(f"{n}. {c[0][:30]}", *c[1:]) for n, c in enumerate(clauses, 1)]
    options = {k: more.pop(k) for k in ("notes", "chosen") if k in more}
    return analysed(pdf("SERVICE AGREEMENT", *[f"{n}. {c[0]}" for n, c in enumerate(clauses, 1)]), *[says(*items, **options)] * 4, **more)[0]


def one(clause, who, sentence, **parts):
    r = contract((clause, who, sentence, parts))
    assert len(r.findings) == 1, r.withheld
    return r.findings[0], r


# --- What is read ----------------------------------------------------------------------------------------------------

def test_a_clause_is_read_with_the_list_that_ends_its_sentence():
    collection = identify_provisions(extracted(supply_agreement()))
    read, _, nothing = passages(collection)
    first = next(p for p in read if p.provisions[0].number == "2.1")
    assert [p.number for p in first.provisions] == ["2.1", "(a)", "(b)", "(i)", "(ii)"] and first.above == "2 PAYMENT"
    words = {i: collection.get(i).original_text for i in nothing}
    assert any("SCHEDULE II" in w for w in words.values()) and not any("shall" in w for w in words.values())


@pytest.mark.parametrize("make", [supply_agreement, rent_agreement])
def test_every_clause_ends_in_exactly_one_list(make):
    document = extracted(make())
    collection = identify_provisions(document)
    r, _ = analysed(make(), *[says()] * 9)
    read, left, nothing = passages(collection)
    once = [p.provision_id for passage in read for p in passage.provisions] + list(left) + nothing
    assert sorted(once) == sorted(p.provision_id for p in collection.provisions)
    assert {*r.without_content, *r.not_analysed} == set(once) and not set(r.without_content) & set(r.not_analysed)


def test_a_clause_that_only_describes_is_read_too():
    read, _, nothing = passages(identify_provisions(extracted(pdf("SERVICE AGREEMENT", "1. This Agreement is governed by the laws of India. The courts at Pune have jurisdiction.", "2. Painting."))))
    assert [p.provisions[0].number for p in read] == ["1"] and len(nothing) == 2


def test_a_very_long_list_is_cut_between_its_items_and_keeps_its_sentence():
    items = "\n".join(f"({c}) the payment of charge {c} " + "and of every further sum that is due under it " * 20 + ";" for c in "abcdefghjklmnop")
    read, left, _ = passages(identify_provisions(extracted(pdf("LOAN AGREEMENT\n1. The Borrower shall be liable for:", items))))
    assert len(read) > 1 and not left and max(p.tokens() for p in read) <= PASSAGE_TOKENS
    assert all("The Borrower shall be liable for" in p.text() for p in read)


def test_every_request_fits_the_free_tier():
    agent = create_contract_analyst(llm=ScriptedLLM([]))
    clauses = "\n".join(f"{n}. The Tenant shall " + "pay every sum that is due " * 30 + "." for n in range(1, 30))
    for batch in batches(passages(identify_provisions(extracted(pdf("RENT AGREEMENT", clauses))))[0]):
        assert request_tokens(read_clauses_task(agent, batch, "rental agreement", "x" * 300, "y" * 1500), agent) + ANSWER_RESERVE <= 8000


def test_the_choice_for_the_summary_fits_the_free_tier():
    agent = create_contract_analyst(llm=ScriptedLLM([]))
    lines = ["[F001] Tenant | The Tenant must pay." + " more" * 20] * 1000
    from src.understanding.reading import estimated_tokens
    fitting = lines[:SUMMARY_TOKENS // estimated_tokens(lines[0])]
    assert request_tokens(choose_summary_task(agent, fitting, "rental agreement", "y" * 1500), agent) + ANSWER_RESERVE <= 8000


# --- What is accepted ------------------------------------------------------------------------------------------------------

def test_duties_and_rights_by_party_with_clause_page_and_time():
    r, llm = supply(PAY, LEAVE, SECRET, LATE)
    pay, = r.of("Client", "duty")
    assert (pay.number, pay.page_numbers, [t.value for t in pay.times], pay.meaning) == ("2.1", [1], ["10 days"], "compared")
    assert r.of("Either party", "right")[0].times[0].value == "30 days" and r.of(None, "duty")[0].amounts[0].value == "10% per year"
    assert "(b) the other half when the Works are complete" in llm.meaning_prompts[0]  # compared with the whole clause
    assert "duty of the Client: The Client must pay" in llm.meaning_prompts[0]


@pytest.mark.parametrize("sentence, kind", [
    ("The Tenant must pay.", "duty"), ("The Tenant must not sublet.", "prohibition"), ("The Lender may sell it.", "right"), ("The Lender need not tell anyone.", "right"),
    ("The Tenant cannot assign it.", "prohibition"), ("The Tenant must pay, and may not wait.", "duty"), ("The rent is high.", "statement"), ("If the parties cannot agree, the dispute must be referred.", "duty"),
    ("Neither party may terminate.", "prohibition")])
def test_the_kind_is_read_from_the_sentence(sentence, kind):
    assert kind_of(sentence) == kind


@pytest.mark.parametrize("numbers, shown", [(["2", "2.1", "(a)"], "2.1 (a)"), (["2", "21"], "2 21"), (["4.", "4.1"], "4.1"), ([], None)])
def test_a_clause_number_is_as_short_as_it_can_be(numbers, shown):
    assert clause_number(numbers) == shown


@pytest.mark.parametrize("who, sentence, clause, doubt", [
    ("Sub\u2011lessee", "The Sub\u2011lessee must pay.", "The Sub Lessee shall pay.", None),
    ("Sub Lessee/Tenant", "The Sub Lessee/Tenant must pay.", "The Tenant shall pay.", None),
    ("Both parties", "Both parties must not end it.", "Neither Party shall terminate it.", None),
    ("Lender", "If the Borrower defaults, the Lender may sell it.", "The Lender may sell it if the Borrower defaults.", None),
    ("Lender", "The Borrower must pay the Lender and the bank its costs.", "The Borrower shall pay the Lender.", "does not start with"),
    ("Client", "The Client must pay.", "The sum shall be paid.", "does not name the Client"),
    ("Sub Lessor", "The Sub Lessor must acquire it.", "The Sub Lessor may resume it and the Lessor shall acquire it.", "check which"),
    ("Lessor", "The Lessor must acquire it.", "The Sub Lessor may resume it and the Lessor shall acquire it.", "check which"),
    ("Sub Lessor", "The Sub Lessor may enter.", "The Sub Lessor may enter.", None)])
def test_when_to_check_who_is_meant(who, sentence, clause, doubt):
    doubts = party_doubts(who, sentence, clause)
    assert (doubts == []) if doubt is None else any(doubt in d for d in doubts)


def test_one_party_written_in_several_ways_is_listed_once():
    data = pdf("SUB-LEASE DEED", "1. The Sub Lessee shall pay the rent.", "2. The Sub-lessee shall insure the flat.", "3. The Sub Lessee/Tenant shall pay by cheque.", "4. NBCC/MoHUA may revise the charges.")
    r, _ = analysed(data, *[says(("1. The", "Sub Lessee", "The Sub Lessee must pay the rent."), ("2. The", "Sub-lessee", "The Sub-lessee must insure the flat."),
                                  ("3. The", "Sub Lessee/Tenant", "The Sub Lessee/Tenant must pay by cheque."), ("4. NBCC", "NBCC/MoHUA", "NBCC/MoHUA may revise the charges."))] * 2)
    assert [t.party for t in r.findings] == ["Sub Lessee"] * 3 + ["NBCC/MoHUA"]


def test_either_party_is_not_turned_into_both():
    """Seen live. "Both parties may end it" can be read as: only together."""
    r, _ = supply((LEAVE[0], "Both parties", "Both parties may terminate this Agreement by thirty days' notice."))
    assert (r.findings[0].party, r.findings[0].sentence) == ("Either party", LEAVE[2])
    f, _ = one("Both parties may visit the site.", "Both parties", "Both parties may visit the site.")
    assert f.party == "Both parties"


def test_either_party_is_somebody():
    r, _ = supply((LEAVE[0], None, LEAVE[2]))
    assert r.findings[0].party == "Either party"


@pytest.mark.parametrize("item, reason", [
    (("2.1 The Client", "Client", "The Client must pay half of the price within twenty days."), "do not say"),
    (("4.1 Either party", "Either party", "Either party may validly terminate this Agreement."), "legal conclusion"),
    (("4.1 Either party", "Ramesh Kumar", "Ramesh Kumar may terminate this Agreement."), "not in the document"),
    (("4.1 Either party", None, "Neither party must not terminate this Agreement."), "twice"),
])
def test_a_wrong_sentence_is_refused_and_its_clause_is_named(item, reason):
    r, _ = supply(item)
    assert r.findings == [] and reason in r.withheld[0].reason
    assert "did not pass" in r.not_analysed[r.withheld[0].cited_blocks[0]]


def test_a_sentence_about_a_clause_that_was_not_shown_is_refused():
    r, _ = analysed(supply_agreement(), *[json.dumps({"findings": [{"clause": "P0999", "who": None, "to": None, "sentence": "The Client must pay.", "conditions": [], "exceptions": [], "time": None, "runs_from": None}], "notes": [], "nothing": []})] * 4)
    assert r.findings == [] and "not shown" in r.withheld[0].reason and r.status == "nothing_found"


def test_a_sentence_that_means_something_else_is_refused_by_the_second_reading():
    wrong = "The Client must not pay half of the price within ten days of signing."
    r, _ = supply((PAY[0], "Client", wrong), LEAVE, differs={wrong: ("different", "the Client has to pay")})
    assert [t.party for t in r.findings] == ["Either party"] and "the Client has to pay" in r.withheld[0].reason
    assert r.status == "partial"


def test_a_party_the_clause_does_not_name_is_marked():
    r, _ = supply((LATE[0], "Client", "The Client must pay interest at 10 per cent a year on a late payment."))
    assert "does not name the Client" in r.findings[0].check[0]


# --- Explaining a provision ----------------------------------------------------------------------------------------------

def test_a_provision_is_explained_next_to_its_unchanged_text():
    clause = "The Provider shall indemnify the Client against loss caused by its staff, except loss caused by the Client."
    sentence = "The Provider must indemnify the Client against loss caused by its staff, except loss caused by the Client."
    r = contract((clause, "Provider", sentence, {"to": "Client", "exceptions": ["except loss caused by the Client"]}),
                 notes=[{"clause": "1. The Provider", "hard_words": [{"term": "indemnify", "meaning": "to make good a loss"}, {"term": "estoppel", "meaning": "x"}]}])
    p, = r.provisions
    assert " ".join(p.original_text.split()) == f"1. {clause}" and p.explanation == sentence and p.number == "1" and p.page_numbers == [2]
    assert [t.term for t in p.terms] == ["indemnify"]  # a word that is not in the clause is not explained
    assert r.findings[0].exceptions == ["except loss caused by the Client"]


def test_a_provision_with_several_duties_keeps_them_apart():
    clause = "The Provider shall clean the office every day and shall lock the doors."
    r = contract((clause, "Provider", "The Provider must clean the office every day."), (clause, "Provider", "The Provider must lock the doors."))
    assert [f.sentence for f in r.findings] == ["The Provider must clean the office every day.", "The Provider must lock the doors."]


def test_an_unclear_clause_is_marked_and_not_certain():
    r = contract(("The Provider shall pay the fee within a reasonable time.", "Provider", "The Provider must pay the fee within a reasonable time."),
                 notes=[{"clause": "1. The Provider", "unclear": "it does not say what a reasonable time is"}])
    assert r.provisions[0].ambiguity == "it does not say what a reasonable time is" and not r.findings[0].certain and "not clear" in r.findings[0].check[0]


@pytest.mark.parametrize("sentence, clause, lost", [
    ("The Tenant must pay the whole rent.", "If the Tenant leaves early, it shall pay the whole rent.", "If"),
    ("If the Tenant leaves early, it must pay the whole rent.", "If the Tenant leaves early, it shall pay the whole rent.", None),
    ("The Tenant must not build.", "The Tenant shall not build without the prior written consent of the Owner.", "without the prior written consent"),
    ("The Tenant must pay the rent.", "The Tenant shall pay the rent. If it is late, interest is due.", None)])
def test_a_condition_that_was_left_out_is_noticed(sentence, clause, lost):
    assert lost_condition(sentence, clause) == lost


def test_a_finding_that_lost_its_condition_is_kept_and_marked():
    f, _ = one("If the Client ends the work early, it shall pay the whole fee.", "Client", "The Client must pay the whole fee.")
    assert "no condition is given here" in f.check[0] and not f.certain


def test_a_condition_of_one_list_item_is_not_missed_in_another():
    r, _ = supply(("(a) half of", "Client", "The Client must pay half of the price within ten days of signing."), ("(b) the other", "Client", "The Client must pay the other half when the Works are complete."))
    assert r.findings[0].check == []  # "provided that" belongs to (b)
    r, _ = supply(("(b) the other", "Client", "The Client must pay the other half of the price."))
    assert "provided that" in r.findings[0].check[0]


@pytest.mark.parametrize("words, there", [("within 15 days", True), ("15 days of receiving invoice", True), ("15 days of the receiving the invoice", True), ("within 15 days ... invoice", True), ("within 51 days", False), ("if the goods are complete", True), ("unless the goods are complete", False), ("if complete", False), ("15 days of payment", False), ("", False)])
def test_copied_words_must_stand_in_the_clause(words, there):
    assert copied(words, "The Client shall pay within 15 days of receiving the invoice, if (i) the goods are complete.") is there


def test_a_condition_in_the_models_own_words_is_not_passed_on_as_the_clauses():
    f, _ = one("The Client may end the work if the Provider is late.", "Client", "The Client may end the work if the Provider is late.", conditions=["only after a court order", "if the Provider is late"])
    assert f.conditions == ["if the Provider is late"] and "not in the clause's words" in f.check[0]


# --- Rights and obligations ----------------------------------------------------------------------------------------------

def test_a_duty_gives_the_party_it_is_owed_to_a_right_and_nobody_else():
    _, r = one("The Client shall pay the Provider Rs. 500.", "Client", "The Client must pay the Provider Rs. 500.", to="Provider")
    assert [(x.party, x.basis, x.source_provision_id) for x in r.rights] == [("Provider", "owed", r.findings[0].provision_id)]
    _, r = one("The Client shall keep the office clean.", "Client", "The Client must keep the office clean.", to="Provider")
    assert r.rights == [] and r.obligations[0].responsible_party == "Client"  # the clause does not name the Provider


def test_a_prohibition_is_an_obligation_and_a_right_is_not():
    r = contract(("The Provider shall not copy the plans.", "Provider", "The Provider must not copy the plans."), ("The Client may visit the site.", "Client", "The Client may visit the site."))
    assert [(o.kind, o.responsible_party) for o in r.obligations] == [("prohibition", "Provider")] and [(x.party, x.basis) for x in r.rights] == [("Client", "stated")]


def test_reciprocal_duties_stay_two():
    clause = "The Provider shall deliver the goods and the Client shall pay for the goods."
    r = contract((clause, "Provider", "The Provider must deliver the goods."), (clause, "Client", "The Client must pay for the goods."))
    assert [o.responsible_party for o in r.obligations] == ["Provider", "Client"]


def test_who_is_unknown_stays_unknown():
    f, r = one("The garden shall be watered every day.", None, "The garden must be watered every day.")
    assert f.party is None and r.obligations[0].responsible_party is None


def test_the_same_duty_in_two_clauses_is_listed_once_with_both():
    r = contract(("The Client shall pay the fee of Rs. 500.", "Client", "The Client must pay the fee of Rs. 500."), ("As said, the Client shall pay the fee of Rs. 500.", "Client", "The Client must pay the fee of Rs. 500."),
                 ("The Client shall pay the fee of Rs. 900.", "Client", "The Client must pay the fee of Rs. 900."))
    assert [len(f.also_in) for f in r.findings] == [1, 0] and len(r.provisions) == 3  # both clauses are explained by it


LONG = "keep every one of the tools of the other side in a dry room in the same town for"


@pytest.mark.parametrize("first, second", [
    (f"The Client must {LONG} Rs. 500.", f"The Client must {LONG} Rs. 900."), (f"The Client must {LONG} Rs. 500.", f"The Client may {LONG} Rs. 500."),
    (f"The Client must {LONG} Rs. 500.", f"The Client must not {LONG} Rs. 500."), (f"The Client must try, and must {LONG} Rs. 500.", f"The Client must try, and must not {LONG} Rs. 500.")])
def test_sentences_that_differ_in_one_word_that_matters_are_never_merged(first, second):
    r = contract((first, "Client", first), (second, "Client", second))
    assert [f.sentence for f in r.findings] == [first, second]


# --- Money ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sentence, expected", [
    ("The Tenant must pay Rs. 25,000 each month.", [("sum", "25000 INR", "INR")]),
    ("Interest of 12% per annum must be paid.", [("percentage", "12% per year", None)]),
    ("The Borrower must pay a penalty of Rs. 500 and 2% of the sum.", [("sum", "500 INR", "INR"), ("percentage", "2%", None)]),
    ("The Tenant must deposit six months' rent.", [("multiple", None, None)]),
    ("The rent is Rs. ________ per month.", [("blank", None, "INR")]),
    ("The Tenant must pay the rent.", [])])
def test_amounts_keep_their_unit_and_currency(sentence, expected):
    assert [(a.amount_type, a.value, a.currency) for a in amounts_in(sentence)] == expected


@pytest.mark.parametrize("sentence, often", [("Rent is paid monthly.", "monthly"), ("Pay on or before the 7th day of each succeeding month.", "monthly"),
                                             ("Interest at 12% per annum is due.", None), ("Interest at 12% per annum is paid every quarter.", "quarterly"), ("The fee is paid once.", None)])
def test_a_yearly_rate_is_not_a_yearly_payment(sentence, often):
    assert frequency_of(sentence) == often


def test_a_payment_has_payer_receiver_and_deadline():
    f, r = one("The Client shall pay the Provider Rs. 5,000 every month within 7 days of receiving the invoice.", "Client",
               "The Client must pay the Provider Rs. 5,000 every month within 7 days of receiving the invoice.", to="Provider", time="within 7 days", runs_from="receiving the invoice")
    m, = r.financial_commitments
    assert (m.value, m.status, m.responsible_party, m.benefiting_party, m.frequency, m.deadline) == ("5000 INR", "must_be_paid", "Client", "Provider", "monthly", "within 7 days")
    assert (m.calculation, m.source_provision_id) == ("stated", f.provision_id)


@pytest.mark.parametrize("clause, who, sentence, status", [
    ("The Provider shall insure the tools for Rs. 90,000.", "Provider", "The Provider must insure the tools for Rs. 90,000.", "only_mentioned"),
    ("The Client may deduct Rs. 200 from the fee.", "Client", "The Client may deduct Rs. 200 from the fee.", "may_be_claimed"),
    ("The price of the tools is Rs. 90,000.", None, "The price of the tools is Rs. 90,000.", "only_mentioned"),
    ("The Provider shall refund Rs. 200.", "Provider", "The Provider must refund Rs. 200.", "must_be_paid")])
def test_a_figure_is_not_always_a_sum_to_pay(clause, who, sentence, status):
    _, r = one(clause, who, sentence)
    m, = r.financial_commitments
    assert m.status == status and m.responsible_party == (who if status == "must_be_paid" else None)


RENT = ("The Tenant shall pay a monthly rent of Rs. 25,000.", "Tenant", "The Tenant must pay a monthly rent of Rs. 25,000.")
DEPOSIT = ("The Tenant shall deposit six months' rent.", "Tenant", "The Tenant must deposit six months' rent.")


def test_a_total_is_calculated_only_if_every_number_is_stated():
    def deposit(*clauses):
        return next(m for m in contract(*clauses).financial_commitments if m.amount_type == "multiple")
    whole = deposit(RENT, DEPOSIT)
    assert whole.calculation == "calculated" and whole.calculated == "150,000 INR (6 x 25,000, the monthly rent)" and whole.value is None  # never shown as the contract's own figure
    assert (deposit(DEPOSIT).calculation, deposit(DEPOSIT).calculated) == ("inputs_missing", None)
    second = ("From the second year the Tenant shall pay a monthly rent of Rs. 30,000.", "Tenant", "From the second year the Tenant must pay a monthly rent of Rs. 30,000.")
    assert deposit(RENT, second, DEPOSIT).calculation == "inputs_missing"  # which of the two?


# --- Deadlines --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("words, kind, value, unit", [
    ("on 1 April 2026", "date", "2026-04-01", None), ("within fifteen days", "duration", "15 days", "days"), ("for 11 months", "duration", "11 months", "months"),
    ("on or before the 7th day of each month", "recurring", None, None), ("within 24 hours", "duration", "24 hours", "hours"), ("without delay", "other", None, None)])
def test_time_limits(words, kind, value, unit):
    t = time_limit(words, None)
    assert (t.kind, t.value, t.unit) == (kind, value, unit)


def test_a_deadline_keeps_what_it_runs_from_and_gets_no_date():
    _, r = one("The Client shall pay within 15 days of receiving the invoice.", "Client", "The Client must pay within 15 days of receiving the invoice.", time="within 15 days", runs_from="receiving the invoice")
    d, = r.deadlines
    assert (d.value, d.trigger, d.responsible_party) == ("15 days", "receiving the invoice", "Client")


def test_an_invented_start_of_a_time_limit_is_left_out_and_said():
    f, r = one("The Client shall pay within 15 days.", "Client", "The Client must pay within 15 days.", time="within 15 days", runs_from="signing of this agreement")
    assert r.deadlines[0].trigger is None and "start of the time limit" in f.check[0]


def test_a_date_and_a_period_in_one_clause_are_two():
    _, r = one("This Agreement runs for 11 months from 1 April 2026.", None, "This Agreement runs for 11 months from 1 April 2026.", time="for 11 months", runs_from="1 April 2026")
    assert [(d.kind, d.value) for d in r.deadlines] == [("duration", "11 months"), ("date", "2026-04-01")]


# --- Summary ----------------------------------------------------------------------------------------------------------------

def sections(r):
    return {s.title: s for s in r.summary.sections}


def test_the_summary_has_its_eight_sections_and_only_findings():
    r, llm = supply(PAY, LEAVE, SECRET, chosen={"rights_and_obligations": ["F001", "F003"], "termination": ["F002"], "deadlines": ["F001", "F003"], "money": ["F003", "F099"]})
    s = sections(r)
    assert list(s) == ["Document type and purpose", "Parties", "Contract duration", "Main rights and obligations", "Important financial commitments", "Important deadlines and dates",
                       "Termination", "Important conditions and exceptions"]
    assert s["Termination"].finding_ids == ["F002"] and s["Important deadlines and dates"].finding_ids == ["F001"]  # F003 has no time limit
    assert s["Important financial commitments"].finding_ids == [] and "Not found in the clauses that were read" in s["Important financial commitments"].not_specified
    assert r.summary.chosen_by == "model" and "[F001] Client | The Client must pay half" in llm.prompts[-1]


def test_the_model_is_told_what_each_list_of_the_summary_is_for():
    """Seen live: the lists were only named in the form, and the model returned all of them empty."""
    task = choose_summary_task(create_contract_analyst(llm=ScriptedLLM([])), ["[F001] x"], "loan")
    assert all(f"- {name}: " in task.description for name in SummaryAnswer.model_fields)


def test_an_empty_section_says_if_clauses_have_no_result():
    r, _ = supply(PAY)
    assert re.search(r"\d+ clauses have no result, so it may stand there", sections(r)["Termination"].not_specified)


def test_without_phase_2_the_summary_says_so_instead_of_guessing():
    s = sections(supply(PAY)[0])
    assert "Phase 2 was not run" in s["Parties"].not_specified and s["Parties"].lines == [] and "Phase 2 was not run" in s["Document type and purpose"].not_specified


def test_fixed_rules_choose_if_the_model_cannot():
    r, _ = analysed(supply_agreement(), says(PAY, LEAVE), refused(429, DAY_USED_UP))
    s = sections(r)
    assert r.summary.chosen_by == "code" and "daily allowance" in r.summary.note and s["Termination"].finding_ids == ["F002"] and s["Important deadlines and dates"].finding_ids


def test_a_long_contract_shows_the_weightiest_findings_for_the_choice(monkeypatch):
    monkeypatch.setattr("src.analysis.summary.SUMMARY_TOKENS", 30)
    r, llm = supply(PAY, LEAVE, SECRET)
    assert "of 3 findings" in r.summary.note and "drawings" not in llm.prompts[-1]


def test_a_reference_to_a_finding_that_does_not_exist_is_impossible():
    data = supply(PAY)[0].model_dump()
    data["summary"]["sections"][3]["finding_ids"] = ["F999"]
    with pytest.raises(ValueError, match="F999"):
        ContractAnalysis.model_validate(data)


def test_every_result_leads_back_to_its_clause():
    r, _ = supply(PAY, LEAVE, SECRET, LATE)
    collection = identify_provisions(extracted(supply_agreement()))
    for f in r.findings:
        p = collection.get(f.provision_id)
        assert f.source_block_ids == p.source_block_ids and f.page_numbers == p.page_numbers
    known = {f.provision_id for f in r.findings}
    assert {x.source_provision_id for x in [*r.rights, *r.obligations, *r.financial_commitments, *r.deadlines]} <= known
    for p in r.provisions:
        assert p.original_text == "\n".join(collection.get(i).original_text for i in p.provision_ids)


# --- What is not hidden ------------------------------------------------------------------------------------------------------

def test_a_clause_with_shall_in_which_nothing_was_found_is_named():
    r, _ = supply(PAY)
    collection = identify_provisions(extracted(supply_agreement()))
    named = {collection.get(i).number for i, why in r.not_analysed.items() if "its words suggest a duty" in why}
    assert {"3.1", "5.1"} <= named and r.status == "partial"  # both say "shall", and have no sum of money


def test_a_price_in_which_nothing_was_found_is_named():
    """Seen live: the price list of the annexure was passed over, and the result still said "complete"."""
    r, _ = supply(PAY, LEAVE, SECRET, LATE)
    collection = identify_provisions(extracted(supply_agreement()))
    assert any("Rs. 700" in collection.get(i).original_text and "a sum of money" in why for i, why in r.not_analysed.items()) and r.status == "partial"


def test_a_clause_without_an_answer_is_asked_again_and_then_named():
    r, llm = analysed(supply_agreement(), *[says(PAY, nothing=False)] * 4)
    assert "no entry for" in llm.prompts[1] and "The model gave no answer for it." in r.not_analysed.values()


def test_the_daily_limit_loses_no_clause_silently():
    r, _ = analysed(supply_agreement(), refused(429, DAY_USED_UP))
    assert r.findings == [] and r.status == "nothing_found" and "were not read" in r.limitations[0]


def test_what_could_not_be_compared_is_kept_and_marked():
    r, _ = analysed(supply_agreement(), says(PAY), refused(429, DAY_USED_UP), differs=None)
    assert r.findings[0].meaning == "not_compared" and r.status == "partial" and any("not compared" in limit for limit in r.limitations)


def test_an_answer_that_was_cut_off_is_asked_for_in_halves():
    r, llm = analysed(supply_agreement(), "{\"findings\": [", says(PAY), says(LEAVE), says())
    assert len(llm.prompts) == 4 and {t.party for t in r.findings} == {"Client", "Either party"}


def test_a_judgment_is_not_read_as_a_contract():
    r, llm = analysed(judgment())
    assert r.status == "not_a_contract" and llm.prompts == [] and "not a contract" in r.limitations[0]


def test_items_whose_clause_was_lost_are_read_with_the_sentence_before_them():
    """"3. Any claims by third parties" counts from one again below 15.3, so Phase 3 does not know where it belongs."""
    text = ("RENT AGREEMENT", "15. INDEMNITY\n15.3 The Tenant shall indemnify the Owner against loss arising from:\n1. Any breach by the Tenant;\n2. Any damage to the flat;\n3. Any claims by third parties.")
    collection = identify_provisions(extracted(pdf(*text)))
    lost = [p.provision_id for p in collection.provisions if any(n.code == "parent_uncertain" for n in p.notes)]
    read, left, nothing = passages(collection)
    assert lost and not left and next(p for p in read if lost[0] in p.text()).provisions[0].number == "15.3"
    r, _ = analysed(pdf(*text), *[says(("15.3 The Tenant", "Tenant", "The Tenant must indemnify the Owner against loss from any breach by the Tenant."))] * 3)
    assert "because it follows it" in r.findings[0].check[0] and not r.findings[0].certain


def test_items_after_a_finished_sentence_are_named_and_not_guessed():
    text = ("RENT AGREEMENT", "15. INDEMNITY\n15.3 The Tenant shall indemnify the Owner against loss.", "1. Any breach by the Tenant;\n2. Any damage to the flat;")
    r, _ = analysed(pdf(*text), *[says(("15.3 The Tenant", "Tenant", "The Tenant must indemnify the Owner against loss."))] * 3)
    assert len(r.not_analysed) == 2 and all("not recognised" in why for why in r.not_analysed.values()) and r.status == "partial"
    assert "may be incomplete" in r.findings[0].check[0]  # the clause before them says so


def test_an_item_after_a_recital_is_not_lost_with_it():
    """Recitals are not read, so an item that only follows one may not disappear together with it."""
    collection = identify_provisions(extracted(pdf("SERVICE AGREEMENT", "WHEREAS:", "A. The Client owns a shop;", "3. any further details;")))
    recital, item = collection.provisions[-2:]
    recital.classification.categories = ["background"]  # as Phase 3 finds below a heading
    _, left, nothing = passages(collection)
    assert recital.provision_id in nothing and "not recognised" in left[item.provision_id]


# --- The command ------------------------------------------------------------------------------------------------------------------

def test_a_dry_run_sends_nothing_and_the_output_is_short_unless_asked(tmp_path, monkeypatch, capsys):
    file = tmp_path / "works.pdf"
    file.write_bytes(supply_agreement())
    monkeypatch.setattr("sys.argv", ["x", str(file), "--dry-run"])
    assert script.main() == 0 and "requests" in capsys.readouterr().out

    def run(*options):
        llm = ScriptedLLM([says(PAY, LEAVE)] * 4)
        monkeypatch.setattr(script, "analyse_contract", lambda *a, **k: analyse_contract(*a, **{**k, "llm": llm}))
        monkeypatch.setattr("sys.argv", ["x", str(file), "--json", str(tmp_path / "out.json"), *options])
        assert script.main() == 0
        return capsys.readouterr().out
    short, full = run(), run("--full")
    assert "Main rights and obligations\n    - The Client must pay half" in short and "READ THESE YOURSELF" in short and "╭" not in short and "CLAUSE BY CLAUSE" not in short
    assert "CLIENT\n    MUST\n      - The Client must pay half" in full and "ten days" in full.split("DEADLINES")[1] and "CLAUSE BY CLAUSE" in full
    saved = json.loads((tmp_path / "out.json").read_text())
    assert saved["obligations"][0]["responsible_party"] == "Client" and ContractAnalysis.model_validate(saved).findings[0].provision_id == saved["findings"][0]["provision_id"]
