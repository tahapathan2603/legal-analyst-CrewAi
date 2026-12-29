"""Turns the researcher's answer into a report, and reviews it finding by finding.

The model returns statements and passage ids (ResearcherAnswer). Code does the rest:

  A. Integrity     The id exists; the passage it stands for is an unbroken slice of
                   a retrieved section; a claim that the section lacks something is
                   not contradicted by a part the model was not shown.
                   Fails: the finding is WITHHELD, with the reason. The others stay.
  B. Reasoning     Signs that a statement goes further than its passages: a number or
                   section that is not in them, a remedy they do not name, "employee"
                   where they say "worker", a condition it does not mention
                   (src/guardrails/conditions.py), a detail left to rules, a figure the
                   government may have changed, a question that needs case law.
                   The finding is kept, with a WARNING.
  C. Completeness  Every plan question is there once, its status agrees with the
                   findings that survived, and a gap says what it does and does not
                   mean ("not found in what was reviewed" is never "no such right").
                   Code corrects these itself.

What this cannot do: tell whether a statement is a correct reading of the law. A
finding can quote the right passage, trigger no warning, and still misread it. Every
report says so (INTERPRETATION_LIMIT), and no outcome here is called "verified".
"""

import re
from collections.abc import Iterable
from typing import NamedTuple

from src.guardrails.absence_claims import absence_claims, stands_in
from src.guardrails.conditions import changeable_figure, is_formula, missing_conditions, plain_hyphens, telling
from src.guardrails.research_findings import Passage, RecordedLookup, contradiction, lookups_about, quote_problem
from src.schemas.research_findings import (
    AnswerFinding,
    AnswerQuestion,
    Finding,
    GapType,
    ProvisionReport,
    QuestionResult,
    QuotedPassage,
    ResearcherAnswer,
    ResearchFindingsDraft,
    ReviewNote,
    WithheldFinding,
)
from src.schemas.research_plan import ResearchPlan, ResearchQuestion
from src.tasks.statute_structure import compact_labels

SOURCE_LIMIT = (
    "The statutory text comes from India Code and is not legally verified. Whether it is currently in force, "
    "and whether it applies to the user's facts, is not established."
)
INTERPRETATION_LIMIT = (
    "Automatic checks confirm that every quoted passage is official text that was retrieved. They cannot confirm "
    "that a statement interprets it correctly. A lawyer should check each statement against its passage."
)
NOT_THE_LAWS_SILENCE = "This describes the text reviewed only. It does not mean that no such right or rule exists."

GAP_MEANINGS: dict[str, str] = {
    "none": NOT_THE_LAWS_SILENCE,
    "not_in_text_shown": NOT_THE_LAWS_SILENCE,
    "section_not_retrieved": "A section that was not retrieved may answer this. " + NOT_THE_LAWS_SILENCE,
    "needs_case_law": "Court decisions are not searched by this system.",
    "needs_rules_or_notifications": "Rules and notifications made under the Act are not retrieved by this system.",
    "needs_facts": "The answer depends on facts that were not given.",
}

_NUMBER_WORDS = {w: str(n) for n, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split(), start=2)} | {
    "thirty": "30", "forty": "40", "forty-five": "45", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100"}
# Not "the prescribed period": in the Limitation Act that is the period in its own Schedule.
_DEFERS = re.compile(r"\b(?:prescribed|notified)\b(?!\s+period)|\bspecified\s+(?:by|in)\s+(?:the\s+)?(?:rules|regulations)", re.IGNORECASE)
# "There is no provision for X", not "compensation does not include X", which a section can say itself.
_NAMES_LAW = re.compile(r"\b(?:provisions?|rules?|laws?|sections?|clauses?|acts?|statutes?)\b", re.IGNORECASE)
# What a finding may say someone gets, and the words a passage that gives it would use. Seen live (Q07): "a full
# refund", from a clause about compensation. Wide on purpose: section 18 of RERA says "return the amount".
_REMEDIES = {what: (re.compile(rf"\b(?:{said})", re.IGNORECASE), re.compile(text, re.IGNORECASE)) for what, said, text in (
    ("a refund", r"refund", r"refund|return|repa(?:y|id)|restor|price"),
    ("compensation", r"compensat", r"compensat|damages|amount"),
    ("damages", r"damages\b", r"compensat|damage"),
    ("interest", r"interest\b(?=\s+(?:at|on|from|is|rate))|(?:with|pay|and|plus) interest\b", r"\binterest"),
    ("a penalty", r"penalt", r"penal|\bfine|forfeit"),
    ("a fine", r"fines?\b|fined\b", r"\bfine|penal"),
    ("reinstatement", r"reinstat", r"reinstat"),
    ("a replacement", r"replacement\b", r"replac"),
    ("an injunction", r"injunct", r"injunct|restrain"),
    ("specific performance", r"specific performance\b|specifically perform", r"specific(?:ally)?\s+(?:perform|enforce)|enforce"),
    ("imprisonment", r"imprison", r"imprison"),
    ("gratuity", r"gratuity\b", r"gratuity"),
    ("a bonus", r"bonus\b", r"bonus"),
    ("back wages", r"back[\s-]?wages\b", r"wages"),
)}
_EMPTY_GAP = {"", "none", "null", "n/a", "na", "-"}


class Review(NamedTuple):
    draft: ResearchFindingsDraft
    withheld: list[WithheldFinding]
    corrections: list[str]  # worth one more answer from the model; [] if not
    problems: list[str]  # everything refused, for diagnostics

    @property
    def usable(self) -> bool:
        """False only when the answer made findings and none survived. An honest
        "the text does not answer this" is a usable result."""
        return any(q.findings for q in self.draft.question_results) or not self.withheld

    @property
    def score(self) -> tuple[int, int, int]:
        questions = self.draft.question_results
        return (sum(bool(q.findings) for q in questions), sum(len(q.findings) for q in questions), -len(self.withheld))


def passage_index(evidence: Iterable[RecordedLookup]) -> dict[str, tuple[RecordedLookup, Passage]]:
    return {p.evidence_id: (lookup, p) for lookup in evidence for p in lookup.passages if p.evidence_id}


def _warn(layer, code: str, message: str) -> ReviewNote:
    return ReviewNote(layer=layer, outcome="WARNING", code=code, message=message)


# --- B. Reasoning ------------------------------------------------------------------

def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", plain_hyphens(text))
    words = {n for w, n in _NUMBER_WORDS.items() if re.search(rf"(?<![\w-]){w}(?![\w-])", text, re.IGNORECASE)}
    return set(re.findall(r"\d+", text)) | words


def _without_references(statement: str, lookups: list[RecordedLookup]) -> str:
    """The statement without its own citations: Act years, and the numbers of the
    sections it cites, are not claims about what the passage says."""
    text = re.sub(r"\b(?:Act|Code|Sanhita|Adhiniyam),?\s*(?:of\s+)?\d{4}", " ", statement)
    for lookup in lookups:
        number = re.escape((lookup.result.requested_section or "").strip())
        if number:
            text = re.sub(rf"\b(?:sections?|s\.|ss\.|sec\.)\s*{number}\b", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\bE\d+\b", " ", text)


def _unseen(lookup: RecordedLookup) -> str:
    return f"{lookup.label}: {compact_labels(list(lookup.omitted)) or 'some of its text'}"


def _seen_in(claim, lookups: list[RecordedLookup]) -> tuple[str, Passage] | None:
    """A shown passage that names the thing said to be missing."""
    for words in claim.missing:
        for lookup in lookups:
            for p in lookup.passages:
                if p.evidence_id and stands_in(words, p.text):
                    return " ".join(words), p
    return None


def _absence_notes(text: str, lookups: list[RecordedLookup], cited: Iterable[str] = ()) -> list[ReviewNote]:
    """For an absence claim that nothing contradicts: what the reader should know.
    (`cited` passages are shown next to the statement anyway.)"""
    claims = absence_claims(text)
    if not claims:
        return []
    notes = []
    if partial := [l for l in lookups if not l.text_complete]:
        notes.append(_warn("reasoning", "absence_partly_shown",
                           "This says something is missing, but part of the text was not reviewed: "
                           + "; ".join(_unseen(l) for l in partial) + "."))
    for claim in claims:
        if (seen := _seen_in(claim, lookups)) and seen[1].evidence_id not in cited:
            what, p = seen
            notes.append(_warn("reasoning", "mentioned_in_shown_text",
                               f"Passage {p.evidence_id} ({p.part}) does mention \"{what}\". Read it before relying on this."))
            break
    return notes


def reasoning_notes(statement: str, cited: list[tuple[RecordedLookup, Passage]], conditions: Iterable[str] = (),
                    nearby: Iterable[str] = ()) -> list[ReviewNote]:
    """`nearby`: other findings on the same passages, which the reader sees next to this one."""
    lookups = list({id(l): l for l, _ in cited}.values())
    quoted = "\n".join(p.text for _, p in cited)
    said = " ".join([statement, *conditions])
    own_words = _without_references(said, lookups)
    notes = []

    in_quotes = _numbers(quoted) | ({"1"} if re.search(r"\bone\b", quoted, re.IGNORECASE) else set())
    if extra := sorted(_numbers(own_words) - in_quotes, key=int):
        notes.append(_warn("reasoning", "number_not_in_passage",
                           f"The statement uses {', '.join(extra)}, which the cited text does not contain."))
    if missing := [what for what, (says, gives) in _REMEDIES.items() if says.search(statement) and not gives.search(quoted)]:
        notes.append(_warn("reasoning", "remedy_not_in_passage",
                           f"The statement speaks of {' and '.join(missing)}, which the cited text does not mention."))
    if (re.search(r"\bemployees?\b", statement, re.IGNORECASE) and re.search(r"\bwork(?:er|m[ae]n)", quoted, re.IGNORECASE)
            and not re.search(r"\bemployees?\b", quoted, re.IGNORECASE)):
        notes.append(_warn("reasoning", "worker_not_employee",
                           "The cited text says \"worker\", not \"employee\". An Act's definition of \"worker\" can leave some "
                           "employees out, for example managers. Check that it covers this person."))
    if _DEFERS.search(quoted):  # also if the finding says "prescribed": the reader still does not know the detail
        notes.append(_warn("reasoning", "left_to_rules",
                           "The cited text leaves a detail to rules or a notification, which were not retrieved."))
    if power := changeable_figure(quoted):  # always: the finding cannot know the present figure
        notes.append(_warn("reasoning", "figure_may_have_changed",
                           f"The Act lets the government set a different figure (\"{power}\"). Rules and notifications were "
                           "not read, so the figure in force today may be another one. Check it."))
    for clause in missing_conditions(said, quoted, tuple(nearby)):
        notes.append(_warn("reasoning", "condition_not_mentioned",
                           f"The cited text has a condition that the finding does not mention: \"{clause}\"."))
    if any(c.general and c.topic and _NAMES_LAW.search(c.sentence) for c in absence_claims(statement)):
        notes.append(_warn("reasoning", "absence_beyond_passages",
                           "This says the law has no such provision. The cited passages cannot show that: they say nothing "
                           "about the provisions that were not read."))
    in_text = set(telling(quoted))
    for condition in conditions:
        if (words := telling(condition)) and not in_text.intersection(words):
            notes.append(_warn("reasoning", "condition_not_in_passage",
                               f"The cited text has nothing like this condition: \"{condition}\"."))
    return notes + _absence_notes(statement, lookups, {p.evidence_id for _, p in cited})


# --- A. Integrity, per finding ------------------------------------------------------

def _with_opening_words(cited: list[tuple[RecordedLookup, Passage]]) -> list[tuple[RecordedLookup, Passage]]:
    """The cited passages, and for each cited clause the words it hangs on. Seen live (Q07):
    "(b) to receive ..." quoted alone, where the sub-section opens "The seller is entitled"."""
    out = list(cited)
    for lookup, passage in cited:
        _, clause, whole = passage.part.partition(" of ")
        if passage.part.startswith("clause") and clause:
            out += [(lookup, p) for p in lookup.passages if p.part == f"opening words of {whole}" and all(p is not o for _, o in out)]
    return out


def _build_finding(answer: AnswerFinding, index: dict[str, tuple[RecordedLookup, Passage]],
                   ) -> tuple[Finding | None, list[str]]:
    """The finding with its passages inserted, or the reasons it is withheld."""
    ids = list(dict.fromkeys(i.strip().strip("[]").upper() for i in answer.evidence_ids if i.strip()))
    if not answer.statement.strip():
        return None, ["the statement is empty"]
    if not ids:
        return None, ["it cites no passage; every finding needs at least one evidence id"]
    if unknown := [i for i in ids if i not in index]:
        # Even if other ids are real: what the statement rests on is not all there.
        return None, [f"{', '.join(unknown)} is not the id of any passage shown"]
    cited = [index[i] for i in ids]
    reasons = [f"{p.evidence_id}: {problem}" for lookup, p in cited if (problem := quote_problem(lookup, p.text))]
    lookups = list({id(l): l for l, _ in cited}.values())
    conditions = [c for c in map(_gap_text, answer.conditions) if c and not is_formula(c)]
    if found := contradiction(" ".join([answer.statement, *conditions]), lookups):
        reasons.append("the statement " + found)
    if reasons:
        return None, reasons
    (first, passage), rest = cited[0], cited[1:]
    quoted = _with_opening_words(cited)
    added = quoted[len(cited):]
    return Finding(
        statement=answer.statement.strip(), act_name=first.result.requested_act, section=first.result.requested_section,
        supporting_excerpt=passage.text, source_part=passage.part, source_url=first.result.source_url, evidence_ids=ids,
        further_passages=[QuotedPassage(evidence_id=p.evidence_id, act_name=l.result.requested_act,
                                        section=l.result.requested_section, part=p.part, text=p.text) for l, p in [*rest, *added]],
        conditions=conditions, notes=reasoning_notes(answer.statement, quoted, conditions),
    ), []


# --- C. Completeness, per question ---------------------------------------------------

def _gap_text(gap: str | None) -> str:
    gap = (gap or "").strip()
    return "" if gap.lower().rstrip(".") in _EMPTY_GAP else gap


def _review_gap(q: ResearchQuestion, gap: str, gap_type: GapType, withheld: bool,
                evidence: list[RecordedLookup]) -> tuple[str, list[ReviewNote]]:
    """The reason a question is not fully answered, in words that do not overclaim."""
    about = lookups_about(q.question_id, evidence)
    notes: list[ReviewNote] = []
    refused = contradiction(gap, about, evidence)
    if refused is None:
        for claim in absence_claims(gap):
            if claim.topic and (seen := _seen_in(claim, evidence if claim.general else about)):
                what, p = seen
                refused = (f"says a provision lacks something (\"{claim.sentence[:160]}\"), but passage {p.evidence_id} "
                           f"({p.part}), which was shown, mentions \"{what}\".")
                break
    if refused is not None:
        notes.append(ReviewNote(layer="integrity", outcome="REJECT", code="absence_contradicted",
                                message="The researcher's reason was replaced, because it " + refused))
        gap = "The researcher did not establish an answer from the passages shown."
    else:
        notes += _absence_notes(gap, about)
    if not gap:
        gap = ("The findings proposed for this question did not pass the integrity checks." if withheld
               else "The researcher did not say which part is not answered.")
    return " ".join([gap if gap.endswith((".", "!", "?")) else gap + ".", GAP_MEANINGS[gap_type]]), notes


def _review_question(q: ResearchQuestion, entries: list[AnswerQuestion], index, evidence: list[RecordedLookup],
                     ) -> tuple[QuestionResult, list[WithheldFinding]]:
    findings, withheld, notes = [], [], []
    for entry in entries:
        for item in entry.findings:
            finding, reasons = _build_finding(item, index)
            if finding is None:
                withheld.append(WithheldFinding(question_id=q.question_id, statement=item.statement,
                                                evidence_ids=item.evidence_ids, reasons=reasons))
            else:
                findings.append(finding)
    for f in findings:
        if nearby := [" ".join([o.statement, *o.conditions]) for o in findings
                      if o is not f and set(o.evidence_ids) & set(f.evidence_ids)]:
            f.notes = reasoning_notes(f.statement, _with_opening_words([index[i] for i in f.evidence_ids]), f.conditions, nearby)
    if len(entries) > 1:
        notes.append(_warn("completeness", "duplicate_entries", "The question was answered more than once; the entries were joined."))

    claimed = entries[0].status if entries else "unanswered"
    gap = " ".join(dict.fromkeys(t for e in entries if (t := _gap_text(e.gap))))
    gap_type: GapType = next((e.gap_type for e in entries if e.gap_type != "none"), "none")
    if not findings:
        status = "unanswered"
    elif claimed == "answered" and not withheld and not gap and gap_type == "none":
        status = "answered"
    else:
        status = "partially_answered"
    if entries and status != claimed:
        why = ("no finding is left" if not findings else "a finding was withheld" if withheld
               else "the answer itself names a gap" if claimed == "answered" else "it has findings")
        notes.append(_warn("completeness", "status_corrected", f"Reported as {claimed}; changed because {why}."))
    if status == "answered" and "case_law" in q.source_types:
        notes.append(_warn("reasoning", "case_law_not_searched",
                           "The plan expects this question to need court decisions, which were not searched."))
    reason = None
    if status != "answered":
        if not entries:
            gap = "The researcher returned no result for this question."
        reason, gap_notes = _review_gap(q, gap, gap_type, bool(withheld), evidence)
        notes += gap_notes
    return QuestionResult(
        question_id=q.question_id, question=q.question, related_issue_ids=q.related_issue_ids, status=status,
        findings=findings, unanswered_reason=reason, gap_type=gap_type, notes=notes,
    ), withheld


def review_answer(
    answer: ResearcherAnswer,
    plan: ResearchPlan,
    evidence: Iterable[RecordedLookup],
    provisions: list[ProvisionReport],
    limitations: Iterable[str] = (),
) -> Review:
    """Assemble and review the report. `provisions` and `limitations` are written by code."""
    evidence = list(evidence)
    index = passage_index(evidence)
    results, withheld, corrections, problems = [], [], [], []
    for q in plan.research_questions:
        entries = [e for e in answer.question_results if e.question_id.strip().upper() == q.question_id.upper()]
        result, refused = _review_question(q, entries, index, evidence)
        results.append(result)
        withheld += refused
        said = [f"{q.question_id}: the finding \"{w.statement[:90]}\" was refused: {'; '.join(w.reasons)}" for w in refused]
        problems += said
        if not entries:
            problems.append(f"{q.question_id}: no result was returned for this question.")
            corrections.append(f"{q.question_id}: no result was returned. Include every question.")
        elif refused and not result.findings:
            corrections += said
    known = {q.question_id.upper() for q in plan.research_questions}
    problems += [f"{e.question_id} is not a question of the plan; its entry was ignored."
                 for e in answer.question_results if e.question_id.strip().upper() not in known]
    partial = [l for l in evidence if l.shown_text and not l.text_complete]
    limits = [SOURCE_LIMIT, INTERPRETATION_LIMIT, *limitations]
    limits += [f"Only part of a section was reviewed. Not reviewed: {_unseen(l)}." for l in partial]
    if withheld:
        limits.append(f"{len(withheld)} statement(s) did not pass the integrity checks and are listed separately as withheld.")
    draft = ResearchFindingsDraft(original_query=plan.original_query, question_results=results,
                                  provisions=provisions, limitations=limits)
    return Review(draft, withheld, corrections, problems)


def report_outcome(review: Review) -> str:
    """PASS: every question answered and nothing to note. WARNING: read the notes.
    REJECT: nothing usable. About these checks only, never about the law."""
    if not review.usable:
        return "REJECT"
    noted = review.withheld or any(q.status != "answered" or q.notes or any(f.notes for f in q.findings)
                                   for q in review.draft.question_results)
    return "WARNING" if noted else "PASS"
