"""What to look for in which kind of document. Data only: a new kind is a new entry here.

A profile never limits what is reported. Its fields are asked for by name, and those that were not
found are listed as missing; anything else of importance is reported under its own name. A type that
is not listed gets the general profile of its category, so no document is forced into a wrong one.
"""

import re
from typing import NamedTuple

from src.schemas.understanding import Category


class Profile(NamedTuple):
    key: str
    name: str
    category: Category
    roles: tuple[str, ...]  # the parties it normally has
    fields: dict[str, str]
    also_called: tuple[str, ...] = ()


def _fields(text: str) -> dict[str, str]:
    """"name: what it is" on each line."""
    return dict(tuple(part.strip() for part in line.split(":", 1)) for line in text.strip().splitlines())


_AGREEMENT = """
    agreement_date: date of signing or making
    start_date: when it takes effect
    duration: how long it runs
    termination: how it can be ended, and the notice needed
    governing_law: law and courts chosen, or how disputes are settled"""
_RENT = """
    property_description: what is let
    monthly_rent: rent and how often it is paid
    security_deposit: deposit and its return
    agreement_date: date of signing or making
    start_date: when the letting starts
    duration: how long it runs
    renewal: renewal or extension
    maintenance: who repairs and maintains
    termination: how it can be ended, and the notice needed"""
_SALE = """
    property_description: what is sold, with numbers and area
    sale_price: price
    payment_terms: how and when it is paid, advance or earnest money
    agreement_date: date of signing or making
    possession: when possession or delivery is given
    title: what the seller says about ownership and charges on it"""
_DECISION = """
    court: court or tribunal
    case_number: number of the case
    judges: who decided
    decision_date: date of the decision
    facts: what happened
    legal_issues: questions to be decided
    arguments: what each side said
    reasoning: what the court found and why it decided so
    decision: outcome
    directions: each order made, with who must do what
    appointments: who is appointed as what
    counsel: lawyers, and for whom
    legislation: laws relied on"""
_NOTICE = """
    notice_date: date of the notice
    subject: what it is about
    events: what happened, as the sender tells it
    allegations: what the recipient is said to have done
    demands: what is asked for
    response_deadline: time given to act or answer
    consequences: what is threatened otherwise
    legislation: laws named"""

_ALL = (
    # A. agreements
    Profile("employment_agreement", "employment agreement", "agreement", ("employer", "employee"), _fields("""
        designation: job title and duties
        compensation: salary and benefits
        working_hours: hours and place of work
        probation: probation period
        notice_period: notice to end the employment
        confidentiality: duty of secrecy
        intellectual_property: who owns the work""" + _AGREEMENT),
        ("employment contract", "contract of employment", "appointment letter", "offer letter", "service bond")),
    Profile("rental_agreement", "rental agreement", "agreement", ("landlord", "tenant"), _fields(_RENT),
            ("rent agreement", "rent deed", "tenancy agreement", "leave and license agreement", "leave and licence agreement", "house rent agreement")),
    Profile("lease_deed", "lease deed", "agreement", ("lessor", "lessee"), _fields(_RENT), ("lease agreement", "lease", "deed of lease")),
    Profile("loan_agreement", "loan agreement", "agreement", ("lender", "borrower"), _fields("""
        principal_amount: sum lent
        interest_rate: interest
        repayment_schedule: how and when it is repaid
        instalment_amount: each instalment (EMI)
        prepayment: repaying early, and what it costs
        charges: fees and other charges
        security: collateral
        default: what counts as default and what follows
        penalties: charges for late payment
        guarantor: who guarantees it""" + _AGREEMENT), ("loan contract", "facility agreement", "credit agreement")),
    Profile("service_agreement", "service agreement", "agreement", ("service provider", "client"), _fields("""
        services: work to be done
        fees: price and payment terms
        confidentiality: duty of secrecy
        liability: limits and indemnities""" + _AGREEMENT), ("services agreement", "consultancy agreement", "consulting agreement", "maintenance agreement")),
    Profile("sale_agreement", "sale agreement", "agreement", ("seller", "buyer"), _fields(_SALE + """
        default: what follows if a side does not perform"""), ("agreement to sell", "agreement for sale", "agreement of sale", "sale and purchase agreement")),
    Profile("sale_deed", "sale deed", "agreement", ("seller", "buyer"), _fields(_SALE + """
        registration: registration office, number and stamp duty"""), ("deed of sale", "conveyance deed", "deed of conveyance", "absolute sale deed")),
    Profile("partnership_agreement", "partnership agreement", "agreement", ("partner",), _fields("""
        firm_name: name of the firm
        business: what it does
        capital: what each partner puts in
        profit_sharing: how profit and loss are shared
        management: who decides and signs
        admission_and_retirement: partners joining or leaving""" + _AGREEMENT), ("partnership deed", "deed of partnership", "llp agreement")),
    Profile("non_disclosure_agreement", "non-disclosure agreement", "agreement", ("disclosing party", "receiving party"), _fields("""
        confidential_information: what is confidential
        permitted_use: what it may be used for
        exceptions: what is not confidential
        return_of_information: return or destruction""" + _AGREEMENT), ("confidentiality agreement", "nda", "non disclosure agreement")),
    Profile("agreement", "agreement (general)", "agreement", (), _fields("""
        subject: what is agreed
        obligations: what each side must do
        payment: money to be paid""" + _AGREEMENT)),
    # B. courts
    Profile("court_judgment", "court judgment", "judicial", ("petitioner", "respondent"), _fields(_DECISION), ("judgment", "judgement")),
    Profile("tribunal_decision", "tribunal decision", "judicial", ("applicant", "respondent"), _fields(_DECISION), ("tribunal order", "award", "arbitral award")),
    Profile("court_order", "court order", "judicial", ("petitioner", "respondent"), _fields("""
        court: court or tribunal
        case_number: number of the case
        judges: who made it
        decision_date: date of the order
        reasoning: what the court found and why
        orders: each order made, with who must do what
        appointments: who is appointed as what
        counsel: lawyers, and for whom
        next_date: next hearing"""), ("interim order", "order")),
    Profile("judicial", "judicial document (general)", "judicial", (), _fields(_DECISION)),
    # C. letters
    Profile("legal_notice", "legal notice", "correspondence", ("sender", "recipient"), _fields(_NOTICE), ("notice", "statutory notice")),
    Profile("demand_notice", "demand notice", "correspondence", ("sender", "recipient"), _fields(_NOTICE + """
        amount_demanded: sum claimed"""), ("demand letter", "notice of demand")),
    Profile("reply_to_notice", "reply to a legal notice", "correspondence", ("sender", "recipient"), _fields("""
        reply_date: date of the reply
        notice_replied_to: which notice it answers
        admissions: what is accepted
        denials: what is denied
        explanation: the sender's own account
        demands: what is asked for
        legislation: laws named"""), ("reply to legal notice", "reply notice", "response to legal notice", "reply to notice")),
    Profile("correspondence", "legal letter (general)", "correspondence", ("sender", "recipient"), _fields("""
        letter_date: date
        subject: what it is about
        demands: what is asked for
        response_deadline: time given to answer""")),
    # D. others
    Profile("affidavit", "affidavit", "other_legal", ("deponent",), _fields("""
        declarations: what is sworn, the main numbered statements
        purpose_or_case: the case or authority it is made for
        verification: the verification clause
        date: date of swearing
        place: place of swearing
        notarisation: notary or oath commissioner, with number"""), ("sworn affidavit", "affidavit of evidence")),
    Profile("declaration", "declaration or undertaking", "other_legal", ("declarant",), _fields("""
        declarations: what is declared or promised
        made_to: to whom
        date: date
        place: place"""), ("undertaking", "declaration", "self declaration", "indemnity bond")),
    Profile("government_notification", "government notification", "other_legal", ("issuing authority",), _fields("""
        notification_number: number
        notification_date: date
        legal_power: Act and section it is made under
        subject: what it orders or announces
        applies_to: who or what is affected
        effective_date: from when"""), ("notification", "gazette notification", "circular", "government order")),
    Profile("statute", "statute or rules", "other_legal", (), _fields("""
        title: short title and year
        purpose: what it is for
        applies_to: who or what is covered
        commencement: from when
        main_subjects: what the chapters deal with
        penalties: punishments"""), ("act", "rules", "regulations", "ordinance", "code", "bill")),
    Profile("power_of_attorney", "power of attorney", "other_legal", ("principal", "attorney"), _fields("""
        powers: what may be done
        property_description: property concerned
        date: date
        duration: how long, and whether it can be revoked"""), ("general power of attorney", "irrevocable power of attorney", "special power of attorney", "gpa")),
    Profile("general", "legal document (general)", "other_legal", (), _fields("""
        date: date
        subject: what it is about
        reference_number: its number
        obligations: what someone must do
        legislation: laws named""")),
)
PROFILES = {p.key: p for p in _ALL}
_GENERAL = {"agreement": "agreement", "judicial": "judicial", "correspondence": "correspondence"}


def plain_name(text: str) -> str:
    text = re.sub(r"\([^)]*\)|[^a-z\s]", " ", text.lower().replace("_", " ").replace("-", " "))
    return re.sub(r"\s+", " ", re.sub(r"\b(?:the|a|an)\b", " ", text)).strip()


_BY_NAME = {plain_name(n): p for p in _ALL for n in (p.name, p.key, *p.also_called)}


def find_profile(document_type: str | None, category: Category) -> Profile:
    """The profile of this type, or the general one of its category. Only an exact name counts:
    a "licence agreement for software" is not a rental agreement."""
    known = _BY_NAME.get(plain_name(document_type or ""))
    if known and (known.category == category or category == "mixed"):
        return known
    return PROFILES[_GENERAL.get(category, "general")]


# A title says what a document calls itself. Only whole titles: "Notice" as a clause heading, or
# "Declaration" at the end of a form, is not one.
_TITLES = {name: p for name, p in _BY_NAME.items() if p.key not in _GENERAL.values() and p.key != "general"
           and name not in ("notice", "order", "award", "act", "rules", "regulations", "code", "bill", "lease", "declaration", "undertaking", "circular")}


def profile_of_title(text: str) -> Profile | None:
    return _TITLES.get(plain_name(text)) if len(text) <= 80 else None


_DOCUMENT = re.compile(r"\b(?:agreement|contract|deed|letter|power of attorney|form|declaration|affidavit|certificate|undertaking|notice|mandate|memorandum|"
                       r"receipt|authori[sz]ation|application|policy|indemnity bond|promissory note)\b", re.IGNORECASE)
_PART_OF_ONE = re.compile(r"^\W*(?:(?:the\s+)?(?:schedule|annexure|appendix|exhibit|clause|section|part|article|chapter)\b|\(?\d+[.)]|\(?[a-z][.)]\s)", re.IGNORECASE)


def names_a_document(text: str) -> bool:
    """"VEHICLE SURRENDER LETTER", "Enrolment Form - Income Protect"; not "Schedule I to the Loan Agreement" or
    "14. Policy". Weaker than profile_of_title: at the top of a page it is worth asking about."""
    return len(text) <= 90 and not re.match(r"\W*[a-z]", text) and not text.rstrip().endswith((".", ";", ",")) and bool(_DOCUMENT.search(text)) and not _PART_OF_ONE.match(text)


KNOWN_ROLES = frozenset(w for p in _ALL for r in p.roles for w in r.split()) | frozenset(
    "owner landlord licensor licensee vendor vendee purchaser mortgagor mortgagee guarantor surety witness plaintiff defendant appellant "
    "complainant accused applicant opposite party parties contractor customer consultant company advocate notary partners judge".split())
# The same person cannot normally be both in one document.
OPPOSITE_ROLES = tuple(frozenset(pair) for pair in (
    ("landlord", "tenant"), ("lessor", "lessee"), ("lender", "borrower"), ("seller", "buyer"), ("vendor", "purchaser"), ("employer", "employee"),
    ("petitioner", "respondent"), ("plaintiff", "defendant"), ("appellant", "respondent"), ("applicant", "respondent"), ("sender", "recipient"),
    ("service provider", "client"), ("licensor", "licensee"), ("complainant", "accused"), ("lender", "guarantor"), ("borrower", "guarantor")))
WHO = frozenset(role for pair in OPPOSITE_ROLES for role in pair)


def plain_role(role: str) -> str:
    """"co-borrower" is a borrower."""
    return re.sub(r"^(?:co|joint|first|second)[\s-]+", "", role.lower())


def opposed(a: str, b: str) -> bool:
    return frozenset((plain_role(a), plain_role(b))) in OPPOSITE_ROLES
