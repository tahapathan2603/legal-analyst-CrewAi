"""One issue: the material for the Legal Interpreter, and what of its answer is accepted. Code only.

Passages of the law are taken from the findings of the Legal Research Engine, which copied them from
India Code and checked them. What its review warned about goes along, to the model and to the reader.
"""

from collections.abc import Sequence
from typing import NamedTuple

from src.guardrails.findings_review import INTERPRETATION_LIMIT, SOURCE_LIMIT
from src.interpretation.checks import refusal, resting_on_nothing
from src.schemas.contract_analysis import ContractAnalysis
from src.schemas.legal_interpretation import ContractIssue, InterpretationAnswer, LegalFinding, LegalSource, MissingFact, Point, PointAnswer, RefusedPoint
from src.schemas.research_findings import ResearchFindings
from src.tasks.legal_interpretation import MATERIAL_TOKENS
from src.tasks.meaning_check import Claim, Place, Verdict
from src.understanding.reading import estimated_tokens

CLAUSE_CHARS = 2400  # of the contract's own words
NO_COURTS = "Court decisions were not searched. They can change the answer."
NO_LAW = "The research found no passage of a central Act that bears on this clause. That does not mean there is no such law."


class Material(NamedTuple):
    text: str
    sources: list[LegalSource]
    limitations: list[str]


def legal_sources(research: ResearchFindings) -> list[LegalSource]:
    """Every passage the findings rest on, once."""
    titles = {(p.act_name, p.section): p.section_title for p in research.provisions}
    out: dict[tuple[str, str, str], LegalSource] = {}
    for finding in (f for q in research.question_results for f in q.findings):
        quotes = [(finding.act_name, finding.section, finding.source_part, finding.supporting_excerpt), *((p.act_name, p.section, p.part, p.text) for p in finding.further_passages)]
        for act, section, part, text in quotes:
            url = next((p.source_url for p in research.provisions if (p.act_name, p.section) == (act, section)), finding.source_url)
            out.setdefault((act, section, text), LegalSource(source_id="", act_name=act, section=section, title=titles.get((act, section)), part=part, text=text, url=url))
    return [s.model_copy(update={"source_id": f"L{n}"}) for n, s in enumerate(out.values(), 1)]


def build_material(issue: ContractIssue, clause: str, explanation: str, facts: Sequence[str], research: ResearchFindings) -> Material:
    limits: list[str] = []
    if len(clause) > CLAUSE_CHARS:
        clause = clause[:CLAUSE_CHARS] + " [...]"
        limits.append("The clause is long, and only its beginning was examined together with the law.")
    head = "\n".join(["CLAUSE", clause, "", "IN PLAIN WORDS", explanation[:1500], "", "THE CONTRACT", *facts, "", "QUESTION", issue.question, "", "PASSAGES OF THE LAW"])
    room = MATERIAL_TOKENS - estimated_tokens(head)
    shown, left = [], []
    for s in legal_sources(research):
        size = estimated_tokens(_line(s))
        (shown if size <= room else left).append(s)
        room -= size if s in shown else 0
    if left:
        limits.append(f"Found, but too long to examine together with this clause: {', '.join(dict.fromkeys(s.label for s in left))}.")
    notes = []
    for finding in (f for q in research.question_results for f in q.findings):
        line = f"- {finding.statement}" + (f" Warning: {' '.join(n.message for n in finding.notes)}" if finding.notes else "")
        if (size := estimated_tokens(line)) <= room:
            notes.append(line)
            room -= size
    text = "\n".join([head, *map(_line, shown), *(["", "WHAT THE RESEARCHER NOTED (not law, may be wrong)", *notes] if notes else [])])
    return Material(text, shown, limits)


def _line(s: LegalSource) -> str:
    return f"[{s.source_id}] {s.label}{f' ({s.title})' if s.title else ''}: {' '.join(s.text.split())}"


def research_limits(research: ResearchFindings) -> list[str]:
    """What stayed open, what its review warned about, and what it could not read."""
    out = [f"Not answered by the law that was found: {q.question} {q.unanswered_reason or ''}".strip() for q in research.question_results if q.status != "answered"]
    out += [n.message for q in research.question_results for f in q.findings for n in f.notes]
    for limit in research.limitations:
        if limit.startswith("The facts given were not enough"):
            out.append("The contract does not say enough to be sure which law applies, so the Acts that were searched may be the wrong ones.")
        elif limit not in (SOURCE_LIMIT, INTERPRETATION_LIMIT):  # said once for the whole report
            out.append(limit)
    return list(dict.fromkeys(out))


def _ids(given: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(i.strip("[] ").upper() for i in given))


def problems_in(answer: InterpretationAnswer, material: Material) -> list[str]:
    """Worth one more answer of the model."""
    return [f"\"{text[:80]}\": {why}" for _, text, _, why in _judged(answer, material) if why]


def _judged(answer: InterpretationAnswer, material: Material) -> list[tuple[str, str, list[str], str | None]]:
    """(list it stands in, text, passage ids, why it is refused)."""
    known = {s.source_id: s for s in material.sources}
    labels = " ".join(s.label for s in material.sources)

    def judged(kind: str, point: PointAnswer) -> tuple[str, str, list[str], str | None]:
        ids = [i for i in _ids(point.sources) if i in known]
        return kind, point.text.strip(), ids, refusal(point.text, [known[i] for i in ids], f"{material.text} {labels}", conclusion=kind != "legal_position")

    out = [judged(kind, p) for kind in ("legal_position", "analysis", "implications") for p in getattr(answer, kind)]
    if answer.applies.strip():
        out.append(("applies", answer.applies.strip(), [], refusal(answer.applies, [], material.text, conclusion=True, needs_source=False)))
    return out


def accept(finding: LegalFinding, answer: InterpretationAnswer, material: Material) -> None:
    """Fills the finding with what passes."""
    kept: dict[str, list[Point]] = {"legal_position": [], "analysis": [], "implications": []}
    for kind, text, ids, why in _judged(answer, material):
        if why:
            finding.withheld.append(RefusedPoint(text=text, reason=why))
        elif kind == "applies":
            finding.applicability = text
        else:
            kept[kind].append(Point(text=text, source_ids=ids, meaning="not_compared" if kind == "legal_position" else None))
    finding.sources = material.sources
    finding.missing_facts = [MissingFact(fact=m.fact.strip(), why=m.why.strip()) for m in answer.missing_facts[:4]
                             if m.fact.strip() and not refusal(f"{m.fact} {m.why}", [], material.text, conclusion=True, needs_source=False)]
    _settle(finding, kept, "The model's statements about the law did not pass the checks." if answer.legal_position else NO_LAW, bool(answer.legal_position))


def _settle(finding: LegalFinding, kept: dict[str, list[Point]], why_empty: str, had_position: bool) -> None:
    if kept["legal_position"]:
        finding.status = "interpreted"
        finding.legal_position, finding.analysis, finding.implications = kept["legal_position"], kept["analysis"], kept["implications"]
        return
    # Without a statement of the law there is nothing an analysis could rest on.
    finding.withheld += [RefusedPoint(text=p.text, reason="no statement of the law is left that it could rest on") for p in kept["analysis"] + kept["implications"]]
    finding.status = "not_interpreted" if had_position else "no_law_found"
    finding.legal_position, finding.analysis, finding.implications, finding.applicability = [], [], [], None
    finding.limitations.append(why_empty)


def law_claims(finding: LegalFinding) -> list[Claim]:
    """Each statement of the law, next to the passages it names, for the second reading."""
    known = {s.source_id: s for s in finding.sources}
    return [Claim(p.text, "statement of the law", tuple(Place(f"{finding.finding_id}{i}", known[i].text, known[i].label) for i in p.source_ids)) for p in finding.legal_position]


def settle_meaning(finding: LegalFinding, verdicts: Sequence[Verdict]) -> None:
    """A misread statement of the law goes, and with it every conclusion that rested on the same passages alone."""
    standing, refused = [], []
    for point, verdict in zip(finding.legal_position, verdicts, strict=True):
        if verdict.result in ("different", "not_there"):
            refused.append(point)
            finding.withheld.append(RefusedPoint(text=point.text, reason=f"compared with the passage, it does not mean the same: {verdict.reason}"))
        else:
            point.meaning = "compared" if verdict.result == "same" else "not_compared"
            standing.append(point)
    gone, left = {i for p in refused for i in p.source_ids}, {i for p in standing for i in p.source_ids}
    kept: dict[str, list[Point]] = {"legal_position": standing, "analysis": [], "implications": []}
    for kind in ("analysis", "implications"):
        for point in getattr(finding, kind):
            if resting_on_nothing(point.source_ids, gone, left):
                finding.withheld.append(RefusedPoint(text=point.text, reason="it rests on a passage that was read wrongly"))
            else:
                kept[kind].append(point)
    _settle(finding, kept, "The model's statements about the law did not mean what the passages say.", True)


def clause_of(analysis: ContractAnalysis, issue: ContractIssue) -> tuple[str, str, list[str]]:
    """(original text, explanation, what Phase 4 was not sure about) of the clauses of an issue."""
    clauses = [p for p in analysis.provisions if p.provision_ids[0] in issue.provision_ids]
    clauses.sort(key=lambda p: issue.provision_ids.index(p.provision_ids[0]))
    doubts = list(dict.fromkeys(f"Reading clause {p.number or p.provision_ids[0]}: {w}" for p in clauses for w in p.warnings))
    return "\n".join(p.original_text for p in clauses), " ".join(p.explanation for p in clauses), doubts
