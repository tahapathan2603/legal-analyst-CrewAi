"""What can a provision be about? The categories of each kind of document, and what code can decide itself.

Data first: a new category is a new line. Each line is

    key | what it covers (the model reads this) | words of its heading | words that confirm it in the text

Code decides only where two things agree: the heading names the subject AND the text below it speaks
of it. "TERMINATION" over a text about the price is not decided here. Everything else goes to the
Clause Analyst (src/tasks/provision_classification.py), or stays unclassified if no model is used.
"""

import re
from collections import Counter
from typing import NamedTuple

from src.ingestion.numbering import parse_marker
from src.provisions.boundaries import _AGREED, _RECITAL
from src.schemas.provisions import Provision, ProvisionClassification, ProvisionCollection

OTHER = "other"
MAX_CATEGORIES = 3
TOO_GENERAL = frozenset({"borrower_duties", "client_duties", "general_terms"})  # says little about the clauses below it, so they do not inherit it
# What a recital turns into: from here on it grants or promises something, so what stands below it is no background.
_OPERATIVE = re.compile(r"\bnow\s+know\b|\bnow,?\s+(?:therefore|this)\b|\bhereby\s+(?:\w+\s+)?(?:appoint|nominate|constitute|authori[sz]e|grant|agree)", re.IGNORECASE)
# "The Borrower shall: (i) ... (ii) ...": each item is a duty of its own, with its own subject.
_DUTIES = re.compile(r"\b(?:shall|must|will|may|agrees?|covenants?|undertakes?)\s*(?:that|to)?[\s:;,–—-]*$", re.IGNORECASE)
SHORT = 8  # words: an item like "(i) basic pay;" says nothing without the sentence it belongs to

SHORT_CLOSING = 30  # words: "NOW THEREFORE the parties agree as follows:" closes the recitals, a longer one has terms of its own


class Kind(NamedTuple):
    key: str
    covers: str
    heading: re.Pattern
    words: re.Pattern


def _kinds(text: str) -> tuple[Kind, ...]:
    rows = [[part.strip() for part in line.split(" | ")] for line in text.strip().splitlines()]
    return tuple(Kind(key, covers, *(re.compile(rf"\b(?:{w})\b", re.IGNORECASE) for w in (heading, words))) for key, covers, heading, words in rows)


_CONTRACT = _kinds("""
    background | recitals: who the parties are, why they agree | recitals?|background|whereas|preamble | \\w+
    definitions | meaning of terms, interpretation | definitions?|interpretation|defined terms | means?|includes?|meaning|refers? to
    term_and_renewal | start, duration, renewal, extension | term|terms? of (?:the )?(?:agreement|lease|employment|tenancy)|duration|tenure|period of (?:lease|tenancy|agreement)|renewal|extension|commencement | months?|years?|commenc\\w+|renew\\w*|exten\\w+|effective
    termination | ending it, notice to end it, what follows | (?:termination|ending|cancellation)(?: (?:of )?(?:the|this) \\w+)?|exit|notice period | terminat\\w+|end(?:s|ed)? this|cancel\\w*|notice period|notice
    payment | price, fees, invoices, when and how paid | payments?|fees?|price|consideration|invoic\\w+|charges and payment | pa(?:y|ys|id|yable|yment|yments)|invoices?|fees?|price
    taxes | taxes, duties, stamp duty | tax(?:es|ation)?|gst|stamp duty | tax\\w*|gst|dut(?:y|ies)|tds
    confidentiality | keeping information secret | confidential\\w*|non-?disclosure|secrecy | confidential\\w*|disclos\\w+|secret
    data_protection | personal data and privacy | data protection|privacy|personal data | personal (?:data|information)|privacy
    intellectual_property | who owns work, inventions, marks | intellectual property|ip rights|ownership of (?:work|ip)|inventions? | intellectual property|copyrights?|patents?|inventions?|trade ?marks?|works?
    warranties | representations, warranties, declarations | representations?|warrant(?:y|ies)|declarations? | represents?|warrants?|declares?|confirms?
    indemnity | making good another's loss | indemni\\w+ | indemni\\w+|hold harmless
    liability | limits of liability, damages | (?:limit\\w* of )?liabilit(?:y|ies)|damages | liab\\w+|damages
    default_and_breach | breach, default and its remedies | (?:events? of )?defaults?|breach|remed(?:y|ies)|penalt(?:y|ies) | default\\w*|breach\\w*|fail\\w*|penalt\\w+
    insurance | insurance cover | insurance | insur\\w+
    force_majeure | events beyond control | force majeure|act of god | force majeure|act of god|beyond\\b.{0,30}\\bcontrol|floods?|earthquakes?|epidemics?
    dispute_resolution | arbitration, courts, conciliation | disputes?|arbitration|settlement of disputes|jurisdiction | disputes?|arbitrat\\w+|courts?|conciliat\\w+
    governing_law | which law applies | governing law|applicable law|law | laws?
    notices | how the parties write to each other | notices|(?:service of|manner of) notices?|communications? | address\\w*|e-?mail|post|deliver\\w*|served?
    assignment | passing rights or work to others, subcontracting | assignment|transfer|sub-?contract\\w* | assign\\w*|transfer\\w*|sub-?contract\\w*
    compliance | obeying laws, licences, permits | compliance|statutory (?:compliance|obligations) | compl(?:y|ies|iance)|licen[cs]es?|laws?
    general_terms | amendment, waiver, severability, entire agreement, copies | amendments?|waiver|severability|entire agreement|counterparts | amend\\w*|modif\\w+|waive\\w*|invalid|unenforceable|entire|counterparts?|supersede\\w*
""")
_EMPLOYMENT = _kinds("""
    position_and_duties | post, duties, place of work, transfer | position|designation|duties|job (?:title|description)|appointment|responsibilities|place of work | dut(?:y|ies)|report(?:s|ing)?|designat\\w+|appoint\\w*|work(?:s|ing)?|position
    salary_and_benefits | salary, allowances, bonus, reimbursement | salary|remuneration|compensation|benefits|allowances?|bonus | salary|rs\\.?|allowances?|bonus|provident fund|gratuity|reimburs\\w+|per (?:month|annum)|ctc
    working_hours_and_leave | hours, holidays, leave | (?:working )?hours|leaves?|holidays? | hours?|leaves?|holidays?
    probation | trial period, confirmation | probation\\w*|confirmation | probation\\w*|confirm\\w*
    restrictions_on_employee | non-compete, non-solicitation, other work | non-?compet\\w+|non-?solicit\\w+|exclusivity|restrictive covenants?|outside (?:work|employment)|restraint\\w* | compet\\w+|solicit\\w*|other (?:work|employment|business)
    conduct_and_policies | rules, discipline, property of the employer | (?:code of )?conduct|discipline|policies|company property | conduct|polic(?:y|ies)|disciplin\\w+|misconduct|return
    service_bond | minimum service, training costs | (?:service )?bond|minimum service|training costs? | bond|training|minimum
""")
_PROPERTY = _kinds("""
    property | what is let, with fittings | (?:description of )?(?:the )?(?:property|premises|flat|demised premises)|(?:list of )?(?:fittings|fixtures|furniture) | flat|house|floor|premises|property|square|sq|rooms?|fans?|fittings
    rent | rent, increase, late payment | (?:monthly )?(?:lease )?rent\\w*|escalation|licen[cs]e fee | rent\\w*|licen[cs]e fee
    security_deposit | deposit, deductions and refund | (?:security |refundable )?deposit | deposit
    maintenance_and_repairs | upkeep, repairs, damage | maintenance|repairs?(?: and maintenance)?|upkeep | maint\\w+|repair\\w*|good (?:order|condition)|wear and tear
    utilities_and_outgoings | electricity, water, society charges, property tax | electricity|water|utilities|outgoings|(?:society|maintenance) charges | electric\\w*|water|charges|outgoings|bills?
    use_of_property | permitted use, conduct, alterations | (?:permitted )?use(?: of (?:the )?(?:premises|property|flat))?|alterations? | us(?:e|ed|ing)|alter\\w*|purposes?|residen\\w+
    subletting | giving it to others | sub-?let\\w*|sub-?lease | sub-?let\\w*|sub-?lease|part with possession
    owner_access | entry and inspection | (?:right of )?(?:entry|inspection|access) | enter|inspect\\w*|visit
    possession_and_handover | giving and returning possession | possession|hand(?:ing)? ?over|vacat\\w+|surrender | possession|vacat\\w+|hand\\w* over|keys?
""")
_LOAN = _kinds("""
    loan_and_disbursement | sum lent, purpose, paying it out | (?:the )?(?:loan|facility)|loan amount|disburse\\w+|purpose(?: of (?:the )?loan)? | loan|facility|disburs\\w+|sanction\\w*
    interest | rate, how it is worked out, changes | (?:rate of )?interest(?: rate)? | interest
    repayment | instalments, due dates, mandates | (?:re)?payments?|instal+ments?|emi | repa(?:y|id|yment|yments)|instal+ments?|emi
    prepayment | paying early, foreclosure, its price | pre-?payments?|foreclosure|pre-?closure | pre-?pa\\w+|foreclos\\w+|pre-?clos\\w+
    charges | processing, late and other charges | (?:fees and )?charges|processing fees?|late payment | charges?|fees?
    security | collateral, hypothecation, mortgage | security|collateral|hypothecation|mortgage|pledge | secur\\w+|collateral|hypothecat\\w+|mortgag\\w+|charge|pledg\\w+
    guarantee | guarantor and guarantee | (?:(?:continuing|personal|corporate) )?guarant(?:ees?|y) | guarant\\w+
    borrower_duties | promises and duties of the borrower | (?:borrower'?s? )?(?:covenants?|undertakings?|obligations?) | borrower
    recovery_and_enforcement | recovery, repossession, agents, sale of security | recovery|enforcement|repossession|(?:lender'?s? )?rights(?: of the lender)? | recover\\w*|repossess\\w*|enforce\\w*|possession|sell|sale
    information_sharing | credit bureaus, disclosure of borrower data | (?:credit information|disclosure|cibil).* | credit information|bureau|cibil|disclos\\w+
""")
_SERVICE = _kinds("""
    scope_of_work | services, deliverables, duties of the provider | (?:scope of )?(?:the )?(?:services?|work)|deliverables? | services?|works?|deliver\\w*|perform\\w*
    service_levels | quality, response times, penalties for delay | service levels?|sla|performance standards? | service levels?|response time|uptime|within
    acceptance | testing, approval of the work | acceptance|testing|inspection | accept\\w*|test\\w*|approv\\w+|inspect\\w*
    staff | people of the provider, their wages and safety | staff|personnel|manpower|labour | staff|personnel|employees?|labour|workmen
    client_duties | what the client must provide | (?:duties|obligations|responsibilities) of the client|client'?s? (?:duties|obligations|responsibilities) | client
""")
_SALE = _kinds("""
    property | what is sold, area, boundaries | (?:description of )?(?:the )?(?:property|goods|schedule property) | property|flat|land|area|bounded|goods|survey
    title_and_encumbrances | ownership, charges on it | title|encumbrances?|ownership | title|encumbranc\\w+|owner\\w*
    possession_and_handover | giving possession, documents | possession|delivery|hand(?:ing)? ?over | possession|deliver\\w*|hand\\w* over
    registration | registration of the deed and its cost | registration|execution of (?:the )?sale deed | regist\\w+
""")
_PARTNERSHIP = _kinds("""
    firm_and_business | name, place and business | (?:name|business|place)(?: (?:and|of) .{1,30})? | firm|business|name
    capital | contributions of the partners | capital(?: contributions?)? | capital|contribut\\w+
    profit_sharing | shares of profit and loss | (?:sharing of )?profits?(?: and loss(?:es)?)?(?: sharing)? | profits?|loss(?:es)?
    management | decisions, accounts, bank | management|accounts|bank(?:ing)?|books | manag\\w+|accounts?|bank|partners?
    partners_joining_or_leaving | admission, retirement, death | admission|retirement|death|expulsion | retir\\w+|admi\\w+|death|expel\\w*
""")
_JUDICIAL = _kinds("""
    procedural_history | earlier orders, filing, how the case came here | procedural history|proceedings|history of the case | fil(?:ed|ing)|appeal\\w*|order\\w*|dismiss\\w*
    facts | what happened | (?:brief |admitted )?facts(?: (?:of|in) .{1,30})?|(?:factual )?background | dated|petitioner|respondent|applicant|plaintiff|appellant
    issues | questions to be decided | (?:legal )?issues?(?: .{1,30})?|points? for (?:consideration|determination) | whether|issues?|questions?
    arguments | what a side submits | (?:submissions?|arguments?|contentions?)(?: .{1,40})? | submit\\w*|submission\\w*|contend\\w*|contention\\w*|argu\\w+|counsel
    law_and_precedent | text of laws, earlier judgments | (?:relevant |statutory )?provisions?|(?:applicable |relevant )?law|precedents? | section|act|article|rule|scc|air
    reasoning | how the court reasons | reasons?|reasoning|analysis|discussion|consideration | considered|opinion|therefore|view|hence|court|tribunal
    findings | what the court holds | findings?|conclusions? | hold|held|find|found|conclu\\w+
    directions | orders made, relief, costs, next date | (?:directions?|relief|operative (?:part|order)) | directed|directs?|shall|allowed|dismissed|disposed|costs?|admitted|appointed
""")
_LETTER = _kinds("""
    background | relationship, contract, events | background|facts | agreement|dated|client|contract
    allegation | what the other side is said to have done | allegations?|breach\\w*|defaults? | fail\\w*|not (?:paid|done|answered)|breach\\w*|default\\w*|neglect\\w*
    legal_basis | laws and rights relied on | legal (?:basis|position)|law | section|act|code
    demand | what is asked for | demands? | call(?:ed)? upon|demand\\w*|require\\w*|pay
    deadline | time given to act | time (?:limit|for .{1,20})|deadline | within|days
    consequence | what follows otherwise | consequences? | proceedings|legal action|failing which|liable|court
    response | admissions, denials and own account in a reply | (?:reply|response|denials?)(?: .{1,30})? | den(?:y|ies|ied)|admit\\w*|incorrect|false
    rights_reserved | rights kept, copies kept | reservation of rights|without prejudice | reserv\\w+|without prejudice|copy
""")
_AFFIDAVIT = _kinds("""
    identity | who swears it, and in what position | (?:identity|deponent) | aged|resid\\w+|petitioner|respondent|deponent
    declaration | a fact that is sworn or declared | (?:declarations?|statements?) | that|declare|state|say
    undertaking | a promise | undertakings? | undertake\\w*|shall
    documents | papers named or attached | (?:documents|annexures|enclosures) | annex\\w*|copy|copies|certificate|documents?
    verification | the statement that it is true | verification | verified|true|knowledge|belief
""")
_STATUTE = _kinds("""
    title_and_commencement | short title, extent, start | short title.*|commencement|preliminary|extent | called|extends?|force
    definitions | meaning of terms | definitions?|interpretation | means?|includes?
    application | who or what it applies to, exemptions | application.*|scope|exemptions?|exceptions? | appl(?:y|ies)|exempt\\w*
    authority | bodies and officers, their set-up | (?:authorit(?:y|ies)|board|tribunals?|committees?|officers?)(?: .{1,40})? | appoint\\w*|constitut\\w+|members?|chairperson
    powers | what an authority may do | powers?(?: .{1,40})? | may|power
    duties | what someone must or must not do | (?:duties|obligations?|prohibitions?)(?: .{1,40})? | shall
    rights | what someone is entitled to | rights?(?: .{1,40})?|entitlements? | entitled|rights?
    procedure | applications, time limits, hearings, forms | (?:procedure|registration|applications?)(?: .{1,40})? | appl(?:y|ication)\\w*|within|form|manner
    offences_and_penalties | offences, fines, punishment | (?:offences?|penalt(?:y|ies)|punishments?)(?: .{1,40})? | punish\\w*|fines?|imprison\\w*|penalt\\w+
    appeals | appeal, review | appeals?(?: .{1,30})?|review | appeal\\w*|review
    rule_making | making rules, repeal, savings | (?:power to make rules|rules|repeal.*|savings?) | rules?|repeal\\w*
""")
_AUTHORITY = _kinds("""
    powers | what the attorney may do | powers?(?: .{1,40})? | power|authori[sz]\\w+|sign|represent
    property | the property concerned | (?:description of )?(?:the )?property | property|land|flat
    duration_and_revocation | how long, taking it back | duration|validity|revocation | valid|revo\\w+|irrevocable
    ratification | accepting what the attorney does | ratification | ratif\\w+
""")

_OWN = {
    "employment_agreement": _EMPLOYMENT, "rental_agreement": _PROPERTY, "lease_deed": _PROPERTY, "loan_agreement": _LOAN, "service_agreement": _SERVICE,
    "sale_agreement": _SALE, "sale_deed": _SALE, "partnership_agreement": _PARTNERSHIP, "affidavit": _AFFIDAVIT, "declaration": _AFFIDAVIT,
    "statute": _STATUTE, "government_notification": _STATUTE, "power_of_attorney": _AUTHORITY}


def kinds_for(profile_key: str, group: str) -> tuple[Kind, ...]:
    """The categories of a kind of document: `profile_key` and `group` are Phase 2's Profile.key and .category."""
    own = _OWN.get(profile_key, ())
    if group == "agreement":
        # "payment" beside "rent", "salary" or "repayment" would be two names for one thing.
        double = {"payment"} if own in (_PROPERTY, _EMPLOYMENT, _LOAN) else set()
        return own + tuple(k for k in _CONTRACT if k.key not in double)
    return own or {"judicial": _JUDICIAL, "correspondence": _LETTER}.get(group, _CONTRACT)


def _plain(text: str) -> str:
    return " ".join(text.split())


def body(p: Provision, text: str) -> str:
    """The text without its own number and heading, so that a heading cannot confirm itself."""
    text = _plain(text)
    if p.number and (m := parse_marker(text)):
        text = text[m.end:].strip()
    heading = _plain(p.heading or "")
    return text[len(heading):].lstrip(" :.-–—") if heading and text.startswith(heading) else text


def subjects_of_heading(heading: str, kinds: tuple[Kind, ...]) -> list[Kind]:
    """"Rent and Security Deposit" names two. A word inside a longer phrase does not count: "Notice of Rent Increase"."""
    pieces = [piece for part in re.split(r"\s*(?:,|&|/|;|\s[-–—]\s)\s*", _plain(heading)) for piece in (part, *re.split(r"\s+and\s+", part, flags=re.IGNORECASE))]
    pieces = [re.sub(r"^(?:SCHEDULE|ANNEXURE|APPENDIX)\s+(?:[IVX]+|\d+|[A-Z])\b\W*|^(?:JUDGMENT|ORDER)\s+|^(?:and|the)\s+|\W+$", "", piece, flags=re.IGNORECASE) for piece in (_plain(heading), *pieces)]
    return [k for k in kinds if any(k.heading.fullmatch(piece) for piece in pieces if piece)][:MAX_CATEGORIES]


def by_code(p: Provision, collection: ProvisionCollection, kinds: tuple[Kind, ...]) -> ProvisionClassification | None:
    """What the heading and the words show together. None: code cannot say. Call it for a parent before its children."""
    known = {k.key: k for k in kinds}
    text = body(p, collection.whole_text(p.provision_id))
    if p.heading and _RECITAL.match(p.heading) and _OPERATIVE.search(p.original_text):
        return None
    if p.heading and (named := subjects_of_heading(p.heading, kinds)):
        if confirmed := [k.key for k in named if k.words.search(text)]:
            return ProvisionClassification(categories=confirmed, basis="heading", certain=True)
        if not text:
            return ProvisionClassification(categories=[k.key for k in named], basis="heading", note="There is only a heading, and no text to compare it with.")
        return None
    if "background" in known and not p.number and (_RECITAL.match(text) or _AGREED.match(text) and len(text.split()) <= SHORT_CLOSING):
        return ProvisionClassification(categories=["background"], basis="heading", certain=True)
    parent = collection.get(p.parent_id) if p.parent_id else None
    if p.heading or not parent or parent.classification.basis not in ("heading", "parent"):
        return None
    if TOO_GENERAL.intersection(parent.classification.categories):
        return None
    if shared := [c for c in parent.classification.categories if c in known and known[c].words.search(text)]:
        return ProvisionClassification(categories=shared, basis="parent", certain=parent.classification.certain)
    return None


def only_heads(p: Provision, collection: ProvisionCollection) -> bool:
    """"9. INSURANCE AND MAINTENANCE", with no text of its own but with clauses below it: its subject is theirs."""
    return p.kind == "provision" and bool(p.heading) and not body(p, p.original_text) and bool(collection.children(p.provision_id))


def from_children(p: Provision, collection: ProvisionCollection) -> ProvisionClassification | None:
    """What at least a third of the clauses below it are about."""
    below = [c.classification for c in collection.children(p.provision_id) if c.classification.categories]
    counts = Counter(k for c in below for k in c.categories)
    common = [k for k, n in counts.most_common(MAX_CATEGORIES) if 3 * n >= len(below) and k != OTHER]
    return ProvisionClassification(categories=common, basis="children", certain=all(c.certain for c in below)) if common else None


def is_fragment(p: Provision, parent: Provision | None = None) -> bool:
    """An item that only ends the sentence of its parent: "(i) basic pay;", "(b) who is employed in the police service". Or a short entry
    of a schedule, such as "2. One water heater"."""
    text = body(p, p.original_text)
    if p.schedule_id and p.schedule_id == p.parent_id:
        return bool(p.number) and len(text.split()) <= SHORT
    goes_on = text[:1].islower() and not (parent and _DUTIES.search(parent.original_text))
    return bool(p.parent_basis == "numbering" and p.number and p.number.startswith("(") and (len(text.split()) <= SHORT or goes_on))


def from_parent(p: Provision, collection: ProvisionCollection) -> ProvisionClassification | None:
    """The subject of a fragment is that of the sentence it belongs to."""
    parent = collection.get(p.parent_id).classification if p.parent_id else None
    return ProvisionClassification(categories=parent.categories, basis="parent", certain=parent.certain, subject=parent.subject) if parent and parent.categories else None
