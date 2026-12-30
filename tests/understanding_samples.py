"""More made-up legal documents, and answers a good model would give about them.

The answers are written by hand. They test what the program does with an answer; they say nothing
about how well a real model reads. No real person, case or company.
"""

import json
import re

from src.ingestion.pipeline import extract_document
from src.schemas.document import ExtractedDocument
from tests.document_samples import Pages, judgment, legal_notice, rent_agreement, service_agreement

EMPLOYMENT = """EMPLOYMENT AGREEMENT
This Agreement is made on 1 June 2026 between Sample Software Private Limited, the Employer, and Meera Example, the Employee.
1. Position
The Employee is appointed as Senior Engineer at the Pune office.
2. Pay
The Employer shall pay a gross salary of Rs. 18 lakh a year in twelve equal monthly parts.
3. Notice
Either party may end the employment by sixty days' written notice.
4. Confidentiality
The Employee shall keep the Employer's business information secret during the employment and for two years after it.
5. Governing law
This Agreement is governed by the laws of India. The courts at Pune have jurisdiction."""

# No date anywhere, no interest rate, two borrowers and a guarantor.
LOAN = """LOAN AGREEMENT
Between Example Finance Limited, the Lender, and Ravi Sample and Sunita Sample, jointly the Borrowers. Kiran Example stands as Guarantor.
1. The Lender lends the Borrowers a sum of Rs. 10,00,000.
2. The Borrowers shall repay the loan in 36 equal monthly instalments.
3. If two instalments are unpaid, the whole balance becomes payable at once.
4. The rate of interest shall be ____________ per year."""

SALE_DEED = """SALE DEED
This Deed of Sale is executed on 12.03.2026 at Nashik by Mr. Arun Example, the Vendor, in favour of Mrs. Leela Sample, the Purchaser.
1. The Vendor sells Plot No. 45, Survey No. 112/3, measuring 200 square metres at Nashik.
2. The Purchaser has paid the full price of Rs. 32,00,000 by bank transfer.
3. The Vendor has handed over vacant possession today and states that the plot is free from any mortgage or claim."""

AFFIDAVIT = """AFFIDAVIT
I, Farah Example, aged 41 years, residing at 7 Sample Road, Lucknow, do hereby solemnly affirm and state as under:
1. That I am the petitioner in Writ Petition No. 77 of 2026 and know the facts of the case.
2. That my original mark sheet was lost on 3 January 2026.
Verification
Verified at Lucknow on 9 February 2026 that the contents of paragraphs 1 and 2 are true to my knowledge.
DEPONENT"""

NOTIFICATION = """MINISTRY OF EXAMPLE AFFAIRS
NOTIFICATION
New Delhi, the 4th March, 2026
S.O. 1234(E). In exercise of the powers conferred by section 5 of the Example Safety Act, 2015, the Central Government appoints the 1st day of April, 2026 as the date on which the Example Safety Rules, 2026 come into force.
2. These rules apply to every factory with more than fifty workers."""

RECIPE = """Lentil soup for four
Wash two cups of lentils and leave them in water for an hour.
Fry an onion in oil until it is brown, then add the lentils and a litre of water.
Cook for thirty minutes and add salt."""


def pdf(*texts: str) -> bytes:
    """Each text starts on a new page. Lines in capitals and short numbered lines are bold."""
    pages = Pages()
    for n, text in enumerate(texts):
        if n:
            pages.new_page()
        for line in text.split("\n"):
            pages.add(line, bold=line.isupper() or bool(re.fullmatch(r"\d\. [A-Z][a-z ]{2,24}|Verification", line)))
    return pages.bytes()


def extracted(data: bytes, name: str = "document.pdf", ocr=None) -> ExtractedDocument:
    return extract_document(data, name, ocr)


# --- Answers ------------------------------------------------------------------------------------

def at(prompt: str, words: str) -> str:
    """The id of the first block in the prompt with these words. b9999 if there is none."""
    body = prompt.split("<document>")[-1].split("</document>")[0]
    return next((m[1] for m in re.finditer(r"^\[(b\d+)\] (.*)$", body, re.MULTILINE) if words in m[2]), "b9999")


def classified(category: str, kind: str | None, words: str, certainty: str = "clear", **more):
    """An answer to the first question. `words` is the evidence."""
    return lambda prompt: json.dumps({
        "category": category, "document_type": kind, "certainty": certainty, "reasoning": "It says so.", "alternatives": [], "sub_documents": [],
        "evidence": [{"block_id": at(prompt, words), "words": words}] if words else []} | {k: v(prompt) if callable(v) else v for k, v in more.items()})


def part(parties=(), facts=(), names=(), topics=(), unclear=()):
    """Tuples, with the words of the source block instead of its id:
    parties (name, kind, roles, words) facts (field, value, words[, note]) names (type, value) topics (topic, words, words) unclear (text, words)."""
    def answer(prompt: str) -> str:
        return json.dumps({
            "parties": [{"name": n, "kind": k, "roles": list(r), "block_ids": [at(prompt, w)]} for n, k, r, w in parties],
            "facts": [{"field": f[0], "value": f[1], "block_ids": [at(prompt, f[2])], "inferred": len(f) > 3, "note": f[3] if len(f) > 3 else None} for f in facts],
            "names": [{"type": t, "value": v, "block_ids": [at(prompt, v)]} for t, v in names],
            "topics": [{"topic": t, "from_block": at(prompt, a), "to_block": at(prompt, b)} for t, a, b in topics],
            "unclear": [{"text": t, "block_ids": [at(prompt, w)]} for t, w in unclear]})
    return answer


def noted(prompt: str, line: str) -> list[str]:
    """The ids that stand behind a line of the notes the overview is written from."""
    m = re.search(rf"^- [^\n]*{re.escape(line)}[^\n]*\[([b\d, to]+)\]$", prompt, re.MULTILINE)
    return re.findall(r"b\d+", m[1]) if m else ["b9999"]


def overview(purpose, subject, summary=(), events=()):
    """Each sentence is (text, words of the note it rests on)."""
    def one(prompt, item):
        return {"text": item[0], "block_ids": noted(prompt, item[1])}
    return lambda prompt: json.dumps({"purpose": one(prompt, purpose), "subject_matter": one(prompt, subject),
                                      "events": [one(prompt, i) for i in events], "summary": [one(prompt, i) for i in summary]})


CASES = {
    "rental": (rent_agreement, "r.pdf", "rental_agreement", [
        classified("agreement", "rental agreement", "RENT AGREEMENT"),
        part([("Asha Example", "individual", ["landlord", "owner"], "This Agreement is made"), ("Vikram Sample", "individual", ["tenant"], "This Agreement is made")],
             [("monthly_rent", "Rs. 25,000 for each month", "Rs. 25,000 for each month"), ("security_deposit", "Rs. 1,50,000", "Deposit\" means"),
              ("agreement_date", "5 March 2026", "This Agreement is made"), ("start_date", "1 April 2026", "Term"), ("duration", "eleven months", "Term"),
              ("termination", "one month's written notice", "Either party may end"), ("late_payment_interest", "12 per cent a year", "interest at 12"),
              ("property_description", "Flat No. 12 on the third floor of Example Heights, Pune", "Flat No. 12 on the third")],
             [("property", "Example Heights, Pune")], [("Rent", "2. Rent", "2.2 The rent"), ("Ending the agreement", "4. Ending", "4.2 If")]),
        overview(("The Owner lets a flat to the Tenant.", "Asha Example"), ("The letting of a flat in Pune.", "property_description"),
                 [("Asha Example lets a flat to Vikram Sample.", "Asha Example"), ("The rent is Rs. 25,000 a month.", "monthly_rent"),
                  ("It runs for 11 months from 1 April 2026.", "duration")])]),
    "employment": (lambda: pdf(EMPLOYMENT), "e.pdf", "employment_agreement", [
        classified("agreement", "Employment Agreement", "is appointed as Senior Engineer"),
        part([("Sample Software Private Limited", "company", ["employer"], "This Agreement is made"), ("Meera Example", "individual", ["employee"], "This Agreement is made")],
             [("designation", "Senior Engineer", "is appointed as"), ("compensation", "Rs. 18 lakh a year", "gross salary"), ("notice_period", "sixty days", "Either party"),
              ("confidentiality", "two years after it", "secret"), ("governing_law", "the laws of India", "governed by"), ("agreement_date", "1 June 2026", "is made on")]),
        overview(("Sample Software employs Meera Example.", "Meera Example"), ("An engineer's employment.", "designation"),
                 [("The salary is Rs. 18 lakh a year.", "compensation")])]),
    "loan": (lambda: pdf(LOAN), "l.pdf", "loan_agreement", [
        classified("agreement", "loan agreement", "The Lender lends"),
        part([("Example Finance Limited", "company", ["lender"], "Between Example"), ("Ravi Sample", "individual", ["borrower"], "Between Example"),
              ("Sunita Sample", "individual", ["borrower"], "Between Example"), ("Kiran Example", "individual", ["guarantor"], "Between Example")],
             [("principal_amount", "Rs. 10,00,000", "lends"), ("repayment_schedule", "36 equal monthly instalments", "repay"), ("interest_rate", "____", "rate of interest"),
              ("default", "the whole balance becomes payable at once", "unpaid")]),
        overview(("Example Finance lends money to Ravi Sample and Sunita Sample.", "Ravi Sample"), ("A loan of Rs. 10,00,000.", "principal_amount"),
                 [("The loan is repaid in 36 instalments.", "repayment_schedule")])]),
    "service": (service_agreement, "s.docx", "service_agreement", [
        classified("agreement", "service agreement", "Service Agreement"),
        part([("Example Services LLP", "company", ["service provider"], "Between Example"), ("Sample Traders", "unknown", ["client"], "Between Example")],
             [("fees", "Rs. 8,000", "Rs. 8,000"), ("payment_terms", "within 45 days of the invoice", "45 days"), ("start_date", "1 May 2026", "Start date")]),
        overview(("Example Services LLP does accounts for Sample Traders.", "Sample Traders"), ("Accounting services.", "fees"), [("Work starts on 1 May 2026.", "start_date")])]),
    "sale_deed": (lambda: pdf(SALE_DEED), "sd.pdf", "sale_deed", [
        classified("agreement", "sale deed", "SALE DEED"),
        part([("Arun Example", "individual", ["seller", "vendor"], "Deed of Sale"), ("Leela Sample", "individual", ["buyer", "purchaser"], "Deed of Sale")],
             [("sale_price", "Rs. 32,00,000", "full price"), ("property_description", "Plot No. 45, Survey No. 112/3, measuring 200 square metres at Nashik", "Plot No. 45"),
              ("agreement_date", "12.03.2026", "Deed of Sale"), ("possession", "The Vendor has handed over vacant possession today", "vacant")]),
        overview(("Arun Example sells a plot to Leela Sample.", "Arun Example"), ("The sale of a plot at Nashik.", "property_description"),
                 [("The price is Rs. 32 lakh.", "sale_price")], [("The plot was sold on 12.03.2026.", "agreement_date")])]),
    "notice": (legal_notice, "n.pdf", "legal_notice", [
        classified("correspondence", "legal notice", "You are called upon to pay"),
        part([("Vikram Sample", "individual", ["recipient"], "Vikram Sample"), (None, "unknown", ["sender"], "instructions from my client")],
             [("demands", "pay within 15 days of receiving this notice", "called upon"), ("response_deadline", "15 days", "called upon"),
              ("subject", "Demand for payment of Rs. 4.5 lakh", "Sub:"), ("allegations", "you have paid nothing till today", "paid nothing")]),
        overview(("The sender demands the repayment of a loan.", "demands"), ("A loan of Rs. 4.5 lakh.", "subject"), [("He is asked to pay within 15 days.", "response_deadline")])]),
    "judgment": (judgment, "j.pdf", "court_judgment", [
        classified("judicial", "court judgment", "The writ petition is allowed"),
        part([("M. Nagaraj Example", "individual", ["petitioner"], "M. Nagaraj"), ("State of Example", "government", ["respondent"], "State of Example")],
             [("court", "HIGH COURT OF EXAMPLE", "HIGH COURT"), ("case_number", "W.P.(C) 1234 of 2026", "1234 of 2026"), ("judges", "A. B. SAMPLE", "CORAM"),
              ("decision", "The order dated 12.05.2025 is set aside", "set aside"), ("arguments", "no hearing was given", "no hearing"),
              ("legal_issues", "Whether a licence renewal can be refused without a hearing.", "not necessary", "Taken from the two arguments.")],
             topics=[("Arguments", "Learned counsel", "not necessary"), ("Decision", "is allowed", "no order as to costs")]),
        overview(("The court decides a challenge to a refused licence.", "legal_issues"), ("The renewal of a licence.", "legal_issues"),
                 [("The order dated 12.05.2025 is set aside.", "decision")])]),
    "affidavit": (lambda: pdf(AFFIDAVIT), "a.pdf", "affidavit", [
        classified("other_legal", "affidavit", "solemnly affirm"),
        part([("Farah Example", "individual", ["deponent", "petitioner"], "I, Farah")],
             [("declarations", "my original mark sheet was lost on 3 January 2026", "mark sheet"), ("place", "Lucknow", "Verified at"), ("date", "9 February 2026", "Verified at"),
              ("purpose_or_case", "Writ Petition No. 77 of 2026", "petitioner in")], [("address", "7 Sample Road, Lucknow")]),
        overview(("Farah Example states that a mark sheet was lost.", "Farah Example"), ("A lost mark sheet.", "declarations"),
                 [("The mark sheet was lost on 3 January 2026.", "declarations")])]),
    "notification": (lambda: pdf(NOTIFICATION), "g.pdf", "government_notification", [
        classified("other_legal", "government notification", "In exercise of the powers"),
        part([("Central Government", "government", ["issuing authority"], "In exercise")],
             [("notification_number", "S.O. 1234(E)", "S.O."), ("notification_date", "4th March, 2026", "New Delhi"), ("effective_date", "1st day of April, 2026", "In exercise"),
              ("legal_power", "section 5 of the Example Safety Act, 2015", "In exercise"), ("applies_to", "every factory with more than fifty workers", "factory")]),
        overview(("The Central Government brings rules into force.", "Central Government"), ("The start of the Example Safety Rules.", "effective_date"),
                 [("The rules apply to factories with more than 50 workers.", "applies_to")])]),
}
