"""What goes into the two requests, and what of the answer is accepted. Code only.

  history_text, clause_list, law_list   the short context of a question: never the whole conversation or contract
  clause_evidence, law_from_finding, law_from_research   everything an answer may rest on, in one form
  fitting            as much evidence as fits into one request, and what did not
  judged             which sentences pass: known ids, no law, figure or verdict from elsewhere
  absence            "it is not in the contract", said by code after a search of the whole text
  listed             "all my duties": the checked findings of Phase 4, without a model
"""

from collections.abc import Sequence

from src.analysis.engine import _EVERYONE
from src.conversation.clauses import Clause, with_word, words_of
from src.conversation.library import SavedDocument
from src.interpretation.checks import asserts_verdict, laws_named, refusal
from src.interpretation.interpret import legal_sources, research_limits
from src.schemas.contract_analysis import ContractFinding
from src.schemas.conversation import Answer, Evidence, GroundedAnswer, LawQuote, QuestionKind, QuestionReading, RefusedSentence, SavedLaw, Sentence, Turn
from src.schemas.legal_interpretation import LegalFinding
from src.schemas.research_findings import ResearchFindings
from src.schemas.statute import cite
from src.tasks.conversation import CLAUSE_LIST_TOKENS, EVIDENCE_TOKENS, HISTORY_TOKENS, LAW_LIST_TOKENS
from src.tasks.meaning_check import Claim, Place
from src.understanding.reading import estimated_tokens

FULL_TURNS = 3  # with their answers; older ones with the question and its clauses only
MOST_LISTED = 25
LAW_LIMIT = "Only central Acts on India Code were searched: no court decisions, State Acts or rules. Show this to a lawyer before you act on it."
KINDS: dict[str, QuestionKind] = {"contract": "document", "law": "legal", "both": "mixed"}


# --- Context ----------------------------------------------------------------------------------------------------------

def _within(lines: Sequence[str], tokens: int) -> list[str]:
    out = []
    for line in lines:
        tokens -= estimated_tokens(line)
        if tokens < 0:
            break
        out.append(line)
    return out


def history_text(turns: Sequence[Turn]) -> str:
    """The newest turns count most, so they are taken first and then put back in order."""
    def full(a: Answer) -> str:
        said = " ".join(s.text for s in a.sentences) or " ".join(a.notes[:1])
        return f"User: {a.question[:300]}\nAnswer: {said[:600]}\nIt rests on: {_places(a)}"
    newest = [full(t.answer) if n < FULL_TURNS else f"Earlier: {t.answer.understood_as[:120]} ({_places(t.answer)})" for n, t in enumerate(reversed(turns))]
    return "\n".join(reversed(_within(newest, HISTORY_TOKENS)))


def _places(a: Answer) -> str:
    return "; ".join(f"{e.evidence_id} = {e.label}" for e in a.evidence[:5]) or "nothing"


def clause_list(clauses: Sequence[Clause]) -> str:
    lines = [f"[{c.clause_id}] {c.number or '-'} {c.heading or ' '.join(c.text.split())[:50]}" for c in clauses]
    shown = _within(lines, CLAUSE_LIST_TOKENS)
    return "\n".join(shown + ([f"(and {len(lines) - len(shown)} more)"] if len(shown) < len(lines) else []))


def law_list(saved: Sequence[SavedLaw]) -> str:
    return "\n".join(_within([f"[{s.law_id}] {s.question[:220]}{f' (for {', '.join(s.provision_ids)})' if s.provision_ids else ''}" for s in reversed(saved)], LAW_LIST_TOKENS))


# --- Understanding the question ---------------------------------------------------------------------------------------

def reading_problems(r: QuestionReading, said: str, clauses: Sequence[Clause], saved: Sequence[SavedLaw]) -> list[str]:
    """`said`: the user's words and the conversation."""
    problems = []
    if not r.question.strip():
        problems.append("question is empty")
    if r.about.strip().lower() not in KINDS:
        problems.append("about must be contract, law or both")
    if laws := laws_named(r.question, said):  # the research engine would take it for a law the user named
        problems.append(f"the question now names {laws[0]}, which the user did not")
    known = {i for c in clauses for i in c.provision_ids} | {s.law_id for s in saved}
    problems += [f"there is no {i}" for i in (*r.clauses, *r.law) if _id(i) not in known][:3]
    return problems


def _id(given: str) -> str:
    return given.strip("[] ").upper()


def settled(r: QuestionReading, question: str, said: str, clauses: Sequence[Clause], saved: Sequence[SavedLaw]) -> QuestionReading:
    """What can be used of it: unknown ids go, and a question with a law from the model's memory is the user's own again."""
    by_id = {i: c.clause_id for c in clauses for i in c.provision_ids}
    laws = {s.law_id for s in saved}
    return r.model_copy(update={
        "question": question if not r.question.strip() or laws_named(r.question, said) else r.question.strip(),
        "about": KINDS.get(r.about.strip().lower(), "document"), "clauses": list(dict.fromkeys(by_id[i] for g in r.clauses if (i := _id(g)) in by_id)),
        "law": [i for g in r.law if (i := _id(g)) in laws], "whole_list": r.whole_list.strip().lower(), "ask_back": (r.ask_back or "").strip() or None})


# --- Evidence ---------------------------------------------------------------------------------------------------------

def clause_evidence(c: Clause) -> Evidence:
    return Evidence(evidence_id=c.clause_id, kind="clause", label=c.label, text=c.text, plain=c.plain, provision_ids=list(c.provision_ids), page_numbers=list(c.page_numbers), warnings=list(c.warnings))


def law_from_finding(f: LegalFinding) -> SavedLaw | None:
    """A finding of Phase 5. None if it has no statement of the law: then there is nothing to answer from."""
    if f.status != "interpreted" or not f.legal_position:
        return None
    sources = {s.source_id: s for s in f.sources}

    def evidence(kind: str, text: str, ids: Sequence[str], unsure: bool = False) -> Evidence:
        named = [sources[i] for i in dict.fromkeys(ids)]
        return Evidence(evidence_id="K", kind=kind, label="; ".join(dict.fromkeys(cite(s.act_name, s.section) for s in named)), text=text,
                        quotes=[LawQuote(label=s.label, text=s.text, url=s.url) for s in named], warnings=["Not compared with the law a second time."] if unsure else [])

    found = [evidence("law", p.text, p.source_ids, p.meaning != "compared") for p in f.legal_position]
    if f.applicability:
        found.append(evidence("interpretation", f.applicability, [i for p in f.legal_position for i in p.source_ids]))
    found += [evidence("interpretation", p.text, p.source_ids) for p in (*f.analysis, *f.implications)]
    open_facts = [f"This could change the answer: {m.fact} ({m.why})" for m in f.missing_facts]
    return SavedLaw(law_id="K", question=f.issue.question, provision_ids=f.issue.provision_ids, evidence=found, limitations=open_facts + f.limitations)


def law_from_research(question: str, research: ResearchFindings) -> SavedLaw | None:
    """Findings of the Legal Research Engine, for a question about the law in general."""
    urls = {(s.act_name, s.section): s.url for s in legal_sources(research)}
    found = []
    for f in (f for q in research.question_results for f in q.findings):
        quotes = [(f.act_name, f.section, f.source_part, f.supporting_excerpt), *((p.act_name, p.section, p.part, p.text) for p in f.further_passages)]
        found.append(Evidence(evidence_id="K", kind="law", label="; ".join(dict.fromkeys(cite(act, section) for act, section, _, _ in quotes)), text=f.statement,
                              quotes=[LawQuote(label=cite(act, section) + (f", {part}" if part else ""), text=text, url=urls.get((act, section)) or f.source_url) for act, section, part, text in quotes],
                              warnings=[n.message for n in f.notes]))
    return SavedLaw(law_id="K", question=question, evidence=found, limitations=research_limits(research)) if found else None


def line(e: Evidence, short: bool = False) -> str:
    if e.kind != "clause":
        what = "What the law says" if e.kind == "law" else "What that may mean (an interpretation)"
        return f"[{e.evidence_id}] {what}, {e.label}: {e.text}"
    words = " ".join(e.text.split())
    if short:
        return f"[{e.evidence_id}] {e.label}, in plain words: {e.plain}"
    return f"[{e.evidence_id}] {e.label}: {words}" + (f"\n  In plain words: {e.plain}" if e.plain else "") + (f"\n  Careful: {' '.join(e.warnings)[:300]}" if e.warnings else "")


def fitting(law: Sequence[Evidence], clauses: Sequence[Evidence]) -> tuple[str, list[Evidence], list[Evidence]]:
    """(text for the model, what it shows, what did not fit). The law first: it was asked for. Nothing is cut short."""
    room, lines, shown, left = EVIDENCE_TOKENS, [], [], []
    for e in (*law, *clauses):
        options = [line(e)] + ([line(e, short=True)] if e.plain else [])
        if fits := next((o for o in options if estimated_tokens(o) <= room), None):
            lines.append(fits)
            shown.append(e)
            room -= estimated_tokens(fits)
        else:
            left.append(e)
    return "\n".join(lines), shown, left


# --- The answer -------------------------------------------------------------------------------------------------------

def judged(answer: GroundedAnswer, shown: Sequence[Evidence], question: str) -> list[tuple[Sentence | None, str, str | None]]:
    """(the sentence if it passes, its text, why it is refused)."""
    known = {e.evidence_id: e for e in shown}
    out = []
    for s in answer.sentences:
        text = s.text.strip()
        ids = list(dict.fromkeys(i for g in s.sources if (i := _id(g)) in known))
        rests_on = [known[i] for i in ids]
        words = " ".join(f"{e.label} {e.text} {e.plain} {' '.join(q.text for q in e.quotes)}" for e in rests_on)
        # "Any transfer without consent is void" may be the clause's own word. Otherwise nobody here decides that.
        own_word = all(e.kind == "clause" for e in rests_on) and asserts_verdict(" ".join(e.text for e in rests_on))
        why = "it names nothing it rests on" if not ids else refusal(text, [], f"{words} {question}", conclusion=not own_word, needs_source=False)
        out.append((None if why else Sentence(text=text, evidence_ids=ids), text, why))
    return out


def answer_problems(answer: GroundedAnswer, shown: Sequence[Evidence], question: str) -> list[str]:
    if answer.found.strip().lower() not in ("yes", "partly", "no"):
        return ["found must be yes, partly or no"]
    if answer.found.strip().lower() != "no" and not answer.sentences:
        return ["there is no sentence, although found is not no"]
    return [f"\"{text[:80]}\": {why}" for _, text, why in judged(answer, shown, question) if why]


def claims_of(sentences: Sequence[Sentence], shown: Sequence[Evidence]) -> list[Claim]:
    known = {e.evidence_id: e for e in shown}
    return [Claim(s.text, "answer", tuple(Place(i, known[i].text, known[i].label) for i in s.evidence_ids)) for s in sentences]


def missing_note(missing: str | None, question: str, shown: Sequence[Evidence]) -> str:
    """The model's words for the gap, unless they bring in something from elsewhere."""
    text = (missing or "").strip().rstrip(".")
    everything = question + " ".join(f"{e.label} {e.text}" for e in shown)
    return f"Not answered by what I found: {text}." if text and not refusal(text, [], everything, conclusion=True, needs_source=False) else "What I found does not answer the whole question."


def refused(pairs: Sequence[tuple[str, str]]) -> list[RefusedSentence]:
    return [RefusedSentence(text=t, reason=why) for t, why in pairs]


def absence(question: str, search_words: Sequence[str], clauses: Sequence[Clause], document: SavedDocument, by_meaning: bool) -> list[str]:
    """Said by code: what was searched, where the words do stand, and why it may be there all the same."""
    words = [w.strip() for w in search_words if words_of(w)][:6] or sorted(words_of(question))[:6]
    notes = [f"I found nothing about this in the contract. I searched all {len(clauses)} parts of it {'by meaning and ' if by_meaning else ''}for the words {', '.join(words)}."]
    if hits := with_word(words, clauses):
        places = "; ".join(f"\"{w}\" in {', '.join(c.label for c in found[:3])}" for w, found in hits.items() if len(found) <= 3)
        if places:
            notes.append(f"Some of these words do stand in it, so look there yourself: {places}.")
    if document.collection.status == "partial":
        notes.append("Part of the document could not be read, so it may stand there: " + " ".join(document.collection.limitations[:2]))
    return notes


# --- Lists, without a model -------------------------------------------------------------------------------------------

def listed(wanted: str, party: str | None, document: SavedDocument, clauses: Sequence[Clause]) -> tuple[list[Sentence], list[Evidence], list[str]] | None:
    """The findings of Phase 4 that the user asks for as a whole. They are checked already. None: there is no such list."""
    a = document.analysis
    ids = {"duties": [f.finding_id for f in a.findings if f.kind in ("duty", "prohibition")], "rights": [f.finding_id for f in a.findings if f.kind == "right"],
           "money": [m.finding_id for m in a.financial_commitments], "deadlines": [d.finding_id for d in a.deadlines],
           "summary": [i for s in (a.summary.sections if a.summary else []) for i in s.finding_ids]}.get(wanted)
    if not ids:
        return None
    findings = [a.get(i) for i in dict.fromkeys(ids)]
    notes = []
    if party and wanted in ("duties", "rights"):
        # "Neither party" and a duty of nobody in particular concern everyone.
        def concerns(f: ContractFinding) -> bool:
            return not f.party or party.casefold() in f.party.casefold() or bool(_EVERYONE.match(f.party))
        theirs = [f for f in findings if concerns(f)]
        notes.append(f"These are the {wanted} of the {party}." if theirs else f"I found no {wanted} of the {party}, so these are those of everyone.")
        findings = theirs or findings
    by_id = {i: c for c in clauses for i in c.provision_ids}
    if len(findings) > MOST_LISTED:
        notes.append(f"There are {len(findings) - MOST_LISTED} more. Ask about one subject, or see the whole analysis of Phase 4.")
    findings = findings[:MOST_LISTED]
    evidence = list({by_id[f.provision_id].clause_id: clause_evidence(by_id[f.provision_id]) for f in findings}.values())
    own = [i for i, why in a.not_analysed.items() if not why.startswith("It belongs to another")]
    if own:
        notes.append(f"Phase 4 has no result for {', '.join(by_id[i].label for i in own[:5] if i in by_id)}{' and others' if len(own) > 5 else ''}, so read those yourself.")
    return [Sentence(text=f.sentence, evidence_ids=[by_id[f.provision_id].clause_id], compared=f.meaning == "compared") for f in findings], evidence, notes
