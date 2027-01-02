"""The overall summary: eight sections, made of findings that were already checked.

The model only chooses, by id, which findings matter most. Every sentence of the summary is one that
was compared with its clause before, so the summary cannot say anything the clauses do not. Code
checks that a choice fits its section (a deadline has a time limit), and chooses by fixed rules if
the request fails. Type, purpose and parties come from Phase 2.
"""

import re

from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.schemas.contract_analysis import ContractAnalysis, ContractFinding, ContractSummary, SummaryAnswer, SummarySection
from src.schemas.understanding import DocumentUnderstanding
from src.tasks.contract_analysis import SUMMARY_TOKENS, choose_summary_task
from src.tasks.document_understanding import ask
from src.understanding.reading import estimated_tokens

NO_PHASE_2 = "Not specified: Phase 2 was not run for this file (scripts.understand_document, then --understanding)."
_ENDING = re.compile(r"\bterminat\w+|\bcancel\w*|\brevok\w+|\bend(?:s|ed)? (?:this|the) (?:agreement|lease|contract|employment|tenancy|service)|\bre-?enter|\brepossess\w*|\bvacate\b|\bsurrender\b|\bforfeit\w*|\bresign\w*|\bforeclos\w+", re.IGNORECASE)
_LASTING = re.compile(r"\bterm of\b|\bcommenc\w+|\bstarts?\b|\bbegins?\b|\brenew\w*|\bexten(?:d|sion)\w*|\bexpir\w+|\beffective\b|\block-?\s?in\b|\bruns? for\b|\bin force\b|\btenure\b", re.IGNORECASE)
_MATERIAL = frozenset({"term_and_renewal", "termination", "payment", "default_and_breach", "rent", "security_deposit", "salary_and_benefits", "interest", "repayment", "prepayment",
                       "charges", "security", "recovery_and_enforcement", "indemnity", "liability", "restrictions_on_employee", "service_bond", "confidentiality", "scope_of_work"})
FITS = {  # section -> (title, which findings may stand in it, how many)
    "duration": ("Contract duration", lambda f: bool(f.times or _LASTING.search(f.sentence)), 4),
    "rights_and_obligations": ("Main rights and obligations", lambda f: f.kind != "statement", 12),
    "money": ("Important financial commitments", lambda f: bool(f.amounts), 8),
    "deadlines": ("Important deadlines and dates", lambda f: bool(f.times), 8),
    "termination": ("Termination", lambda f: True, 6),
    "conditions": ("Important conditions and exceptions", lambda f: bool(f.conditions or f.exceptions), 6),
}


def weight(f: ContractFinding, categories: list[str]) -> float:
    """How likely a finding matters, for the fixed rules and for what is shown if not all fit."""
    return (2 * bool(f.amounts and f.pays) + bool(f.times) + 2 * bool(_ENDING.search(f.sentence) or _LASTING.search(f.sentence)) + bool(_MATERIAL & set(categories))
            + 0.5 * bool(f.conditions or f.exceptions) + 0.5 * bool(f.party) - 0.5 * (f.kind == "statement"))


def line(f: ContractFinding) -> str:
    return f"[{f.finding_id}] {f.party or '-'} | {f.sentence}"


def summarise(result: ContractAnalysis, understanding: DocumentUnderstanding | None, calls: LLMCallBudget, agent) -> ContractSummary:
    categories = {i: p.categories for p in result.provisions for i in p.finding_ids}
    ranked = sorted(result.findings, key=lambda f: -weight(f, categories.get(f.finding_id, [])))
    shown, room = [], SUMMARY_TOKENS
    for f in ranked:
        room -= estimated_tokens(line(f))
        if room < 0:
            break
        shown.append(f)
    known = {f.finding_id: f for f in shown}

    def fitting(answer: SummaryAnswer) -> dict[str, list[str]]:
        given = {key: dict.fromkeys(i.strip("[] ").upper() for i in getattr(answer, key)) for key in FITS}
        return {key: [i for i in ids if i in known and FITS[key][1](known[i])][:FITS[key][2]] for key, ids in given.items()}

    failed = None
    try:
        order = [f for f in result.findings if f.finding_id in known]  # as in the contract
        answer = ask(calls, "choose_summary", lambda fix: choose_summary_task(agent, [line(f) for f in order], result.document_type, fix),
                     lambda a: [] if fitting(a)["rights_and_obligations"] else ["rights_and_obligations names no id from the list"])
        chosen, by = fitting(answer), "model"
    except LLMStopped as stopped:
        chosen, by, failed = {}, "code", explain(stopped.failure)
    if not any(chosen.values()):
        by = "code"
        own = {"termination": lambda f: bool(_ENDING.search(f.sentence)), "duration": lambda f: bool(_LASTING.search(f.sentence) and (f.times or f.kind == "statement"))}
        chosen = {key: [f.finding_id for f in ranked if own.get(key, fits)(f)][:most] for key, (_, fits, most) in FITS.items()}

    return ContractSummary(sections=[*_from_phase_2(result, understanding), *(_section(key, chosen[key], result) for key in FITS)], chosen_by=by, note=(
        f"Chosen by fixed rules, not by the model. {failed or 'No choice of the model could be used.'}" if by == "code"
        else f"Chosen from the {len(shown)} of {len(result.findings)} findings that fixed rules rated highest." if len(shown) < len(result.findings) else None))


def _section(key: str, ids: list[str], result: ContractAnalysis) -> SummarySection:
    missing = len([why for why in result.not_analysed.values() if not why.startswith("It belongs to another")])
    return SummarySection(title=FITS[key][0], finding_ids=ids, not_specified=None if ids else (
        "Not found in the clauses that were read." + (f" {missing} clauses have no result, so it may stand there." if missing else "")))


def _from_phase_2(result: ContractAnalysis, u: DocumentUnderstanding | None) -> list[SummarySection]:
    kind = f"Type: {result.document_type}" if result.document_type else "Type: not known"
    purpose = f"Purpose: {u.purpose.text}" if u and u.purpose else None
    parties = [f"{p.name or 'Not named in the document'}: {', '.join(r.role for r in p.roles) or 'role not known'}" for p in u.parties] if u else []
    return [SummarySection(title="Document type and purpose", lines=[kind, *([purpose] if purpose else [])], not_specified=None if purpose else "The purpose is not established." if u else NO_PHASE_2),
            SummarySection(title="Parties", lines=parties, not_specified=None if parties else "No party was identified." if u else NO_PHASE_2)]
