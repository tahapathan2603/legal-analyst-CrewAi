"""What the live test of a scanned tribunal order exposed (30 December 2026). The order here is made up."""

import pytest

from src.understanding.patterns import told_as_done
from src.understanding.sources import Sources
from tests.test_document_understanding import NO_OVERVIEW, codes, run, withheld
from tests.understanding_samples import classified, extracted, noted, part, pdf

ORDER = """EXAMPLE COMPANY LAW TRIBUNAL
Case No. 77 of 2024
Arun Example is the Applicant. A.B. Sample Media Private Limited, formerly known as Old Sample Media Private Limited, is the Respondent.
Adv. Kiran Example appears for the Applicant.
1. The Applicant has filed this application under Section 7 of the Insolvency and Bankruptcy Code, 2016. The Respondent has CIN U12345DL2005PTC123456.
2. The Applicant lent the Respondent Rs. 40,00,000 on 5 March 2021, to be repaid by 31 March 2022.
3. Counsel for the Respondent admitted the debt. The default is established under the Code of 2016.
4. The application is admitted. Ms. Meera Sample is appointed as interim resolution professional.
5. The Applicant is directed to deposit Rs. 3,00,000 with the interim resolution professional to meet the immediate expenses."""
PARTIES = [("Arun Example", "individual", ["applicant"], "Arun Example is"), ("A.B. Sample Media Private Limited", "company", ["respondent"], "Arun Example is")]
START = classified("judicial", "tribunal order", "TRIBUNAL")


@pytest.fixture(scope="module")
def order():
    return extracted(pdf(ORDER))


def read(order, answer, last=NO_OVERVIEW):
    flow, llm = run(order, [START, answer, last, last])
    return flow.state.understanding, llm


def summary(*sentences):
    """(text, words of the notes it rests on)"""
    import json
    one = lambda prompt, item: {"text": item[0], "block_ids": [i for words in item[1:] for i in noted(prompt, words)]}  # noqa: E731
    nothing = {"text": "It is a document.", "block_ids": ["b9999"]}
    return lambda prompt: json.dumps({"purpose": one(prompt, sentences[0]), "subject_matter": nothing, "events": [], "summary": [one(prompt, s) for s in sentences]})


# --- An order is not yet done -----------------------------------------------------------------------------

@pytest.mark.parametrize("said, source, wrong", [
    ("The Applicant deposited Rs. 3,00,000.", "The Applicant is directed to deposit Rs. 3,00,000.", True),
    ("Rs. 3,00,000 was deposited.", "The Applicant shall deposit Rs. 3,00,000.", True),
    ("The Tenant has paid the rent.", "The Tenant must pay the rent.", True),
    ("The Respondent supplied the goods.", "The Respondent agrees to supply the goods.", True),
    ("The Applicant was directed to deposit Rs. 3,00,000.", "The Applicant is directed to deposit Rs. 3,00,000.", False),
    ("Rs. 3,00,000 is to be deposited.", "The Applicant shall deposit Rs. 3,00,000.", False),
    ("The loan is repaid in 24 instalments.", "The Borrower shall repay the loan in 24 instalments.", False),
    ("The Tenant paid the deposit.", "The Tenant has paid the deposit and shall pay the rent.", False),
    ("The Lender may act if the Borrower has not paid the rent.", "The Borrower shall pay the rent.", False)])
def test_what_is_ordered_is_not_reported_as_done(said, source, wrong):
    assert told_as_done(said, source) is wrong


def test_a_summary_that_reports_an_order_as_done_shows_the_orders_own_words(order):
    answer = part(PARTIES, [("directions", "Rs. 3,00,000 with the interim resolution professional", "is directed to deposit")])
    u, llm = read(order, answer, summary(("The Applicant deposited Rs. 3,00,000 with the interim resolution professional.", "directions")))
    assert "is directed to deposit Rs. 3,00,000" in u.summary.text and "Applicant deposited" not in u.summary.text and "own_words_shown" in codes(u)
    assert 'the document says: "is directed to deposit"' in llm.prompts[2]  # so that it need not come to that


def test_a_fact_that_reports_an_order_as_done_shows_the_orders_own_words(order):
    u, _ = read(order, part(PARTIES, [("facts", "The Applicant deposited Rs. 3,00,000 with the professional", "is directed to deposit")]))
    assert "is directed to deposit" in u.facts[0].value and u.facts[0].basis == "stated"


# --- Names and laws in a summary ------------------------------------------------------------------------------

def test_known_parties_and_laws_may_be_named_wherever_the_document_names_them(order):
    answer = part(PARTIES, [("facts", "Rs. 40,00,000 on 5 March 2021", "lent the Respondent")])
    u, _ = read(order, answer, summary(
        ("Arun Example lent A.B. Sample Media Private Limited Rs. 40,00,000.", "facts"),
        ("The case under the Insolvency and Bankruptcy Code, 2016 is about a loan of Rs. 40,00,000.", "facts")))
    assert len(u.summary.sentences) == 2 and "summary" not in withheld(u)
    assert any("Bankruptcy Code" in s.quote for s in u.summary.sentences[1].sources)  # the law's own place is cited


def test_a_word_the_document_also_writes_small_is_not_a_name(order):
    sources = Sources(order)
    lent = next(i for i, t in sources.texts.items() if "lent the" in t)
    assert sources.name_not_in("The case went to an Interim Resolution Professional.", [lent]) is None
    assert sources.name_not_in("The case was heard by Meera.", [lent]) == "Meera"
    sources.texts[lent] = "The IRP takes charge."
    assert sources.name_not_in("Control passes to the Insolvency Review Panel.", [lent]) is None
    assert sources.name_not_in("Control passes to the Insolvency Panel.", [lent]) == "Insolvency"


def test_letters_inside_a_number_are_not_a_name(order):
    sources = Sources(order)
    block = next(i for i, t in sources.texts.items() if "CIN" in t)
    assert sources.support("The company has CIN U12345DL2005PTC123456.", [block], list(sources.blocks)).problem is None


# --- What an order contains --------------------------------------------------------------------------------------

def test_an_order_is_asked_for_directions_appointments_and_lawyers(order):
    _, llm = read(order, part(PARTIES))
    assert all(f"- {name}: " in llm.prompts[1] for name in ("directions", "appointments", "counsel", "reasoning"))


def test_laws_that_are_listed_are_not_missing(order):
    u, _ = read(order, part(PARTIES))
    assert "legislation" not in [m.field for m in u.missing] and "directions" in [m.field for m in u.missing]


def test_a_company_and_its_former_name_are_one_party(order):
    old = ("Old Sample Media Private Limited", "company", ["borrower"], "Arun Example is")
    for parties in (PARTIES, [*PARTIES, old]):
        u, _ = read(order, part(parties, names=[("company", "formerly known as Old Sample Media Private Limited")]))
        assert [(p.name, p.other_names) for p in u.parties] == [("Arun Example", []), ("A.B. Sample Media Private Limited", ["Old Sample Media Private Limited"])]
        assert "respondent" in next(e.roles for e in u.entities if e.value.startswith("Old Sample"))


# --- Scans ----------------------------------------------------------------------------------------------------------

def test_a_misread_figure_is_not_dollars_and_a_doubtful_one_is_marked():
    document = extracted(pdf("LOAN AGREEMENT\nThe Lender lives at House $7 and the Borrower at 12 Example Road in Pune.\nThe claim is Rs. 1,00,000 in all, says the Lender in this paper."))
    for b in document.blocks:
        b.confidence = 0.6 if "claim" in b.text else 0.9
    flow, _ = run(document, [classified("agreement", "loan agreement", "LOAN AGREEMENT"), part(), NO_OVERVIEW, NO_OVERVIEW])
    amounts = {e.value: e.note for e in flow.state.understanding.entities if e.entity_type == "amount"}
    assert list(amounts) == ["Rs. 1,00,000"] and "hard to read" in amounts["Rs. 1,00,000"]


def test_a_person_is_listed_once_with_or_without_a_title(order):
    u, _ = read(order, part(PARTIES, names=[("person", "Ms. Meera Sample"), ("person", "Meera Sample")]))
    assert sum("Meera" in e.value for e in u.entities) == 1
