"""From explained clauses (Phase 4) to questions of law, and to the query for the Legal Research Engine. Code only.

The model proposes issues. Here the clause ids are looked up, and two things are refused that would
spoil what comes after: a reason that already answers the question, and an Act or section from the
model's memory. The research engine would take it for one the user named, and read it unasked.
"""

import re
from collections.abc import Sequence

from src.interpretation.checks import asserts_verdict, laws_named
from src.schemas.contract_analysis import ContractAnalysis, ProvisionAnalysis
from src.schemas.legal_interpretation import ContractIssue, IssueAnswer
from src.schemas.understanding import DocumentUnderstanding
from src.tasks.legal_interpretation import ISSUE_TOKENS
from src.understanding.reading import estimated_tokens

NEUTRAL_REASON = "A statute may say something about such a clause."
EXPLANATION_CHARS = 900  # of one clause in a query
_CONTEXT = re.compile(r"\b(?:date|place|state|jurisdiction|governing_law|address|location|type_of_employment|designation)\b|_date$|^date_|_place$", re.IGNORECASE)


def clause_line(p: ProvisionAnalysis) -> str:
    return f"[{p.provision_ids[0]}] {p.heading + ': ' if p.heading else ''}{p.explanation}"


def issue_batches(provisions: Sequence[ProvisionAnalysis]) -> list[list[ProvisionAnalysis]]:
    out: list[list[ProvisionAnalysis]] = []
    room = 0
    for p in provisions:
        size = estimated_tokens(clause_line(p))
        if not out or size > room:
            out.append([])
            room = ISSUE_TOKENS
        out[-1].append(p)
        room -= size
    return out


def with_id(provisions: Sequence[ProvisionAnalysis], provision_id: str) -> ProvisionAnalysis | None:
    """Also by the id of a list item that belongs to the clause."""
    return next((p for p in provisions if provision_id.strip("[] ") in p.provision_ids), None)


def issue_problems(answer: IssueAnswer, shown: Sequence[ProvisionAnalysis]) -> list[str]:
    clauses = [p for i in answer.clauses if (p := with_id(shown, i))]
    if not clauses:
        return [f"the issue \"{answer.issue[:60]}\" names no clause that was shown"]
    problems = []
    if laws := laws_named(answer.question, " ".join(p.original_text for p in clauses)):
        problems.append(f"the question \"{answer.question[:80]}\" names {laws[0]}, which the clause does not name")
    if asserts_verdict(answer.reason):
        problems.append(f"the reason for \"{answer.issue[:60]}\" already answers the question")
    return problems


def plain_question(p: ProvisionAnalysis, document_type: str | None) -> str:
    return f"What does Indian law say about this term of a {document_type or 'contract'}: {p.explanation[:EXPLANATION_CHARS]}"


def accept_issues(answers: Sequence[Sequence[IssueAnswer]], analysis: ContractAnalysis, requested: Sequence[str] = ()) -> tuple[list[ContractIssue], int]:
    """(issues in order of importance, how many named no clause). `answers`: one list for each request; each is in
    order of importance, so they are taken in turns."""
    issues: list[ContractIssue] = []
    dropped = 0
    ranked = [a for rank in range(max(map(len, answers), default=0)) for batch in answers if rank < len(batch) for a in (batch[rank],)]
    for a in ranked:
        clauses = list({p.provision_ids[0]: p for i in a.clauses if (p := with_id(analysis.provisions, i))}.values())
        if not clauses:
            dropped += 1
            continue
        ids = [p.provision_ids[0] for p in clauses]
        if same := next((i for i in issues if i.question == a.question or (i.provision_ids == ids and i.issue.casefold() == a.issue.casefold())), None):
            same.provision_ids += [i for i in ids if i not in same.provision_ids]
            continue
        names_law = laws_named(a.question, " ".join(p.original_text for p in clauses))
        issues.append(ContractIssue(issue_id="", provision_ids=ids, issue=a.issue.strip(), question=plain_question(clauses[0], analysis.document_type) if names_law else a.question.strip(),
                                    reason=NEUTRAL_REASON if asserts_verdict(a.reason) else a.reason.strip()))
    asked = [p for i in requested if (p := with_id(analysis.provisions, i))]
    for p in asked:  # the user asked, so there is an issue even if the model saw none
        if not any(p.provision_ids[0] in i.provision_ids for i in issues):
            issues.append(ContractIssue(issue_id="", provision_ids=[p.provision_ids[0]], issue=p.heading or f"Clause {p.number or p.provision_ids[0]}",
                                        question=plain_question(p, analysis.document_type), reason="You asked about this clause."))
    for n, issue in enumerate(issues, 1):
        issue.issue_id = f"I{n}"
        issue.numbers = [p.number or p.provision_ids[0] for i in issue.provision_ids if (p := with_id(analysis.provisions, i))]
        issue.requested = bool(asked)
    return issues, dropped


def without_names(text: str, parties: dict[str, str]) -> str:
    """Who they are does not matter for the law, so the query says "the Lender"."""
    for role, name in sorted(parties.items(), key=lambda item: -len(item[1])):
        text = re.sub(rf"(?:\bthe\s+)?{re.escape(name)}", f"the {role}", text, flags=re.IGNORECASE)
    return text


def contract_facts(analysis: ContractAnalysis, understanding: DocumentUnderstanding | None) -> list[str]:
    """What decides which law applies, as far as the contract says it."""
    facts = [f"Agreement: {analysis.document_type or 'type not known'}."]
    roles = list(analysis.parties) or list(dict.fromkeys(f.party for f in analysis.findings if f.party))
    if roles:
        facts.append(f"Parties: {', '.join(roles[:6])}.")
    law = [p for p in analysis.provisions if {"governing_law", "dispute_resolution"} & set(p.categories)]
    facts += [f"On law and courts the contract says: {p.explanation[:200]}" for p in law[:1]]
    for f in understanding.facts if understanding else []:
        if _CONTEXT.search(f.field) and len(facts) < 8:
            facts.append(f"{f.field.replace('_', ' ').capitalize()}: {f.value[:120]}.")
    return [without_names(f, analysis.parties) for f in facts]


def research_query(issue: ContractIssue, analysis: ContractAnalysis, understanding: DocumentUnderstanding | None) -> str:
    """What the Legal Research Engine is asked. It knows nothing of the contract, so the query has to say it."""
    clauses = [p for i in issue.provision_ids if (p := with_id(analysis.provisions, i))]
    words = without_names(" ".join(p.explanation for p in clauses)[:EXPLANATION_CHARS], analysis.parties)
    return "\n".join([issue.question, "", f"The contract says: {words}", *contract_facts(analysis, understanding), "Jurisdiction: India."])
