"""Choose sections from an Act's own contents list, not from memory. choose_sections() runs:

  load_contents     code   the plan's Acts, whole, from the store
  ask_picker        LLM    one request: which titles matter for which question?
  picks_by_words    code   instead, if the model cannot answer: the sections sharing most words
  best_by_words     code   besides the model's choice: up to two sections it passed over
  picked_retrieval  code   the chosen texts, as the retrieval run the later steps expect

The model sees section numbers and titles, with one line of text for a few of them, and answers with ids from the
list ("A1-18"). An id that is not on the list is dropped and recorded, so a section that
does not exist cannot be looked up. Sections the user named are always read, picked or not.

The choice decides what is read, not what is true: every finding still has to cite the text.
"""

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, Field

from src.config.llm import get_llm
from src.config.llm_errors import EXPLANATIONS, LLMCallBudget, LLMStopped
from src.guardrails.research_findings import lookup_key
from src.guardrails.research_plan import user_explicit_leads
from src.legislation.resolver import ResolvedAct, official_name
from src.legislation.schedules import SplitSchedule, _label, _result, is_repealed, pick_entries, plan_words, split_schedule
from src.legislation.store import ActSchedules, ActSections, ActStore, StoredSection, StoreUnavailable
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import (
    ActReplacement,
    LookupOutcome,
    PickedSection,
    PickerRecord,
    QueuedLookup,
    RetrievalQueue,
    RetrievalRun,
    ScheduleNotice,
    SkippedLookup,
)
from src.schemas.statute import StatuteRetrievalInput, StatuteRetrievalResult
from src.tasks.search_words import _words
from src.tasks.source_notes import NOT_MATCHED_MEANS
from src.tools.india_code import STANDARD_LIMITATIONS
from src.tools.india_code_index import IndexUnavailable

MAX_CONTENTS_CHARS = 6000  # an Act with a longer contents list is shortened to its best matches
SHORT_LIST = 40  # measured: every needed section of the Contract Act ranks 4th or better
NEIGHBOURS_OF = 10
SCHEDULE_LIST = 25
ENTRY_CHARS = 110
# Groq counts a request as its prompt plus the length of a recent answer, capped at this reserve, and
# refuses more than 8,000. With 3,000 it refused three of seven live queries: 5,047 + 3,000 = 8,047.
# The longest answer of 57 was 828 tokens (evaluation_runs/phase10_ten_query/REPORT.md).
ANSWER_RESERVE = 1500
MAX_LISTS_CHARS = 24_000  # (8,000 - ANSWER_RESERVE) x 3.8 characters per token (3.89 was the lowest measured)
SHORTEST_LIST = 10  # sections an Act keeps, however long the request
MAX_PICKED = 10  # goes with TEXT_BUDGET_CHARS: more sections need more room (evaluation_runs/phase10_picker/REPORT.md)
WORD_PICKS = 4  # sections per question when code has to choose
# Sections added to the model's own choice. It sees titles, and "Findings of District Commission" does not say
# that the section gives a refund. They come on top: in place of its last picks, they cost needed ones.
MAX_ADDED = 2
ADDED_FROM = 12  # only from the best few, so that nothing is added just to fill the places
MAX_HINTS = 12  # sections shown with a line of their text, over all Acts
HINT_CHARS = 170
_PRIORITY = {"high": 0, "medium": 1, "low": 2}
_ENDING = re.compile(r"(?:ments?|ations?|itions?|tions?|ions?|ives?|ances?|ences?|ings?|ed|es|s|al|e)$")
_REPEALED = re.compile(r"^\W*(?:Repealed|Omitted)\W*$", re.IGNORECASE)


class QuestionPicks(BaseModel):
    question_id: str
    core: list[str] = Field(description="Ids of sections that must be read to answer the question. At most 4.")
    supporting: list[str] = Field(description="Ids of sections that may add something. At most 2.")


class SectionPicks(BaseModel):
    picks: list[QuestionPicks]


@dataclass
class ActContents:
    """One Act as it is offered to the model."""

    key: str  # "A1"
    name: str  # the name later steps use for it
    title: str
    act_id: str
    plan_act: str  # the plan's name for it: differs if the plan named an Act this one replaced
    stored: ActSections
    offered: list[StoredSection]
    shortened: bool = False  # the list was too long to offer whole
    schedules: ActSchedules | None = None
    entries: list[tuple[str, int, int, str]] = field(default_factory=list)  # (id, schedule, entry number, text)
    split: dict[int, SplitSchedule] = field(default_factory=dict)
    hints: dict[str, str] = field(default_factory=dict)  # section number -> a line of its text
    repeals: list[str] = field(default_factory=list)  # Acts of the plan that this one replaced

    def listing(self) -> str:
        some = f" (only {len(self.offered)} of its {len(self.stored.sections)} sections are listed)" if self.shortened else ""
        old = f" (it repealed: {'; '.join(self.repeals)})" if self.repeals else ""
        lines = [f"{self.key}: {self.title.strip().rstrip('.')}{old}{some}"]
        lines += [f"{self.key}-{s.number} {s.title.rstrip('.')}" + (f' | "{self.hints[s.number]}"' if s.number in self.hints else "")
                  for s in self.offered]
        if self.entries:
            lines.append(f"{self.key} Schedule, some entries:")
            lines += [f"{i} {text[:ENTRY_CHARS]}" for i, _, _, text in self.entries]
        return "\n".join(lines)


def rank_sections(sections: Sequence[StoredSection], words: Sequence[str]) -> list[StoredSection]:
    """Best match first (BM25 over the text; a word in the title counts as three more uses)."""
    patterns = [re.compile(rf"\b{re.escape(w)}\w*", re.IGNORECASE) for w in dict.fromkeys(words)]
    uses = [[len(p.findall(s.text)) + 3 * bool(p.search(s.title)) for p in patterns] for s in sections]
    n, average = len(sections), sum(len(s.text) for s in sections) / max(1, len(sections)) or 1
    rarity = [math.log(1 + (n - k + 0.5) / (k + 0.5)) for k in (sum(bool(row[j]) for row in uses) for j in range(len(patterns)))]

    def score(i: int) -> float:
        length = 1.2 * (0.25 + 0.75 * len(sections[i].text) / average)
        return sum(r * u * 2.2 / (u + length) for r, u in zip(rarity, uses[i]))

    return [sections[i] for i in sorted(range(n), key=lambda i: -score(i))]


def shortlist(sections: Sequence[StoredSection], words: Sequence[str]) -> list[StoredSection]:
    """The best matches, and the neighbours of the very best ones: statutes keep related
    sections together, so "Resignation of director" is found next to "Removal of directors"
    even if the user wrote "quits"."""
    place = {id(s): i for i, s in enumerate(sections)}
    ranked = [place[id(s)] for s in rank_sections(sections, words)]
    keep = set(ranked[:SHORT_LIST]) | {i + d for i in ranked[:NEIGHBOURS_OF] for d in (-1, 1)}
    return [s for i, s in enumerate(sections) if i in keep]


def _word_stems(words: Sequence[str]) -> list[str]:
    """Without the ending, so that "replacement" and "defective" find "replace" and "defect"."""
    short = (_ENDING.sub("", w) for w in words)
    return list(dict.fromkeys(s if len(s) >= 5 else w for s, w in zip(short, words)))


def _best_line(section: StoredSection, words: Sequence[str]) -> str:
    """The part of a section that uses the most different words of the question."""
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.;:])\s|(?=\(\d+\) )", re.sub(r"\^\d+|[\[\]*]", "", section.text))]
    title = section.title.strip(" .").lower()
    parts = [p for p in parts if len(p) >= 40 and title not in p.lower()] or parts
    patterns = [re.compile(rf"\b{re.escape(w)}", re.IGNORECASE) for w in dict.fromkeys(words)]
    best = max(parts, key=lambda p: sum(bool(x.search(p[:HINT_CHARS])) for x in patterns))
    return best if len(best) <= HINT_CHARS else best[:HINT_CHARS].rsplit(" ", 1)[0] + " ..."


def shorten_lists(plan: ResearchPlan, contents: Sequence[ActContents], words: Sequence[str]) -> None:
    """Until the request fits, the longest list loses its worst matches. A request that is too
    large is refused every time, and then the model chooses nothing at all."""
    def size() -> int:
        return sum(len(m["content"]) for m in picker_messages(plan, contents)) + MAX_HINTS * (HINT_CHARS + 10)

    while size() > MAX_LISTS_CHARS:
        longest = max((a for a in contents if len(a.offered) > SHORTEST_LIST), key=lambda a: len(a.listing()), default=None)
        if longest is None:
            return
        best = {id(s) for s in rank_sections(longest.offered, words)[:max(SHORTEST_LIST, len(longest.offered) * 3 // 4)]}
        longest.offered, longest.shortened = [s for s in longest.offered if id(s) in best], True


def add_hints(plan: ResearchPlan, contents: Sequence[ActContents], most: int = MAX_HINTS) -> None:
    """Show a line of text for the sections whose words fit a question best. Titles such
    as "Rights and duties of allottees" do not say that the section gives a refund.

    The Acts compete for a question's lines. When every Act got its own best section shown,
    six questions and four Acts asked for 24 lines out of 12, and the best match of the
    fifth question (Consumer Protection Act s. 39, the refund itself) went without."""
    act_of = {id(s): act for act in contents for s in act.offered}
    # "consumer" is everywhere in the Consumer Protection Act, so it must not decide which line is shown.
    in_title = {act.key: set(_word_stems(_words(act.title, set()))) for act in contents}
    sections = [s for act in contents for s in act.offered]
    ranked = []
    asked: dict[int, list[str]] = {}  # the words of every question a section is a good match for
    for order, q in enumerate(plan.research_questions):
        if words := _word_stems(_words(q.question, set())):
            for rank, s in enumerate(rank_sections(sections, words)[:most]):
                ranked.append((rank, order, s))
                asked.setdefault(id(s), []).extend(words)
    left = most
    for _, _, section in sorted(ranked, key=lambda r: r[:2]):
        act, words = act_of[id(section)], asked[id(section)]
        if left and section.number not in act.hints:
            act.hints[section.number] = _best_line(section, [w for w in words if w not in in_title[act.key]] or words)
            left -= 1


def load_contents(plan: ResearchPlan, resolved: Sequence[ResolvedAct], store: ActStore,
                  replacements: Callable[[str], list[ActReplacement]] | None = None,
                  ) -> tuple[list[ActContents], PickerRecord]:
    """The plan's Acts, and a record of those that could not be offered. A repealed Act is
    replaced only if exactly one Act says it repealed it."""
    record = PickerRecord()
    wanted: dict[str, tuple[str, str, str]] = {}  # act_id -> (name, title, the plan's name)
    repeals: dict[str, list[str]] = {}  # act_id -> Acts of the plan it replaced
    for r in resolved:
        if r.act is not None:
            wanted.setdefault(r.act.act_id, (official_name(r), r.act.title, official_name(r)))
            continue
        found, unchecked = [], ""
        if replacements is not None and r.status == "name_not_matched":
            try:
                found = replacements(r.requested)
            except IndexUnavailable as error:
                unchecked = f" Whether another Act replaced it could not be checked: {error}"
        record.replacements += found
        if len(found) == 1:
            wanted.setdefault(found[0].new_act_id, (found[0].new_act, found[0].new_act, r.requested))
            repeals.setdefault(found[0].new_act_id, []).append(r.requested)
        else:
            record.unread_acts[r.requested] = (
                r.note if r.status == "ambiguous"
                else f"no central Act on India Code was matched to this name. {NOT_MATCHED_MEANS}{unchecked}")
    words = _words(" ".join([plan.original_query, *(q.question for q in plan.research_questions), *plan.key_concepts]), set())
    contents: list[ActContents] = []
    for act_id, (name, title, plan_act) in wanted.items():
        try:
            stored = store.sections(act_id)
        except StoreUnavailable as error:
            record.unread_acts[plan_act] = str(error)
            continue
        offered = [s for s in stored.sections if s.text and not _REPEALED.match(s.title)]
        shortened = sum(len(s.number) + len(s.title) + 4 for s in offered) > MAX_CONTENTS_CHARS
        if shortened:
            offered = shortlist(offered, words)
        act = ActContents(f"A{len(contents) + 1}", name, title, act_id, plan_act, stored, offered, shortened,
                          repeals=repeals.get(act_id, []))
        try:
            act.schedules = store.schedules(act_id)
        except StoreUnavailable:
            pass  # reported by schedule_notices
        for k, schedule in enumerate(act.schedules.schedules if act.schedules else [], start=1):
            split = split_schedule(schedule.text) if schedule.text and not is_repealed(schedule.text) else None
            if split is None:
                continue
            act.split[k] = split
            few = split.entries if len(split.entries) <= SCHEDULE_LIST else pick_entries(split, plan_words(plan, plan_act), SCHEDULE_LIST)
            act.entries += [(f"{act.key}-S{k}-{e.number}", k, e.number, e.text.split(". ", 1)[-1]) for e in sorted(few, key=lambda e: e.number)]
        contents.append(act)
    shorten_lists(plan, contents, words)
    for act in contents:
        record.offered[act.title] = len(act.offered) + len(act.entries)
        if act.shortened:
            record.shortened[act.title] = len(act.stored.sections)
    add_hints(plan, contents)
    return contents, record


SYSTEM = (
    "You are a legal research librarian for Indian statutes. You choose which sections a lawyer should read. "
    "You see titles, not the full text, so you never say what the law is."
)
RULES = """For each question, choose ids from the lists below.
- core: must be read to answer the question. Think of the right or duty itself, the remedy, its conditions and exceptions, \
who decides and how to apply, and any time limit, as far as the question asks for them.
- supporting: may add something.
- Choose few. A title that only shares a word with the question is not a reason.
- A title may say it in other words than the user: "Dissolution of marriage" is a divorce.
- If no title fits, leave both lists empty. Use only ids that are listed."""
HINT_RULE = """
- Some titles are followed by one line of the section, in quotes, because its words are close to a question. That is \
not a recommendation: a section without a line may matter more."""


def picker_messages(plan: ResearchPlan, contents: Sequence[ActContents]) -> list[dict[str, str]]:
    questions = "\n".join(f"{q.question_id}: {q.question}" for q in plan.research_questions)
    lists = "\n\n".join(a.listing() for a in contents)
    rules = RULES + (HINT_RULE if any(a.hints for a in contents) else "")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{rules}\n\nTHE USER'S QUERY:\n{plan.original_query}\n\nQUESTIONS:\n{questions}\n\nCONTENTS:\n{lists}"}]


def create_picker_llm() -> BaseLLM:
    return get_llm(temperature=0, max_completion_tokens=ANSWER_RESERVE, reasoning_effort="low")


def ask_picker(llm: BaseLLM, plan: ResearchPlan, contents: Sequence[ActContents], calls: LLMCallBudget) -> SectionPicks:
    """Raises LLMStopped if there is no usable answer; the caller falls back."""

    def request() -> SectionPicks:
        reply = llm.call(picker_messages(plan, contents), response_model=SectionPicks)
        if isinstance(reply, SectionPicks):
            return reply
        return SectionPicks.model_validate(json.loads(reply) if isinstance(reply, str) else reply)

    return calls.run("pick_sections", request)


def accept_picks(plan: ResearchPlan, contents: Sequence[ActContents], picks: SectionPicks, record: PickerRecord) -> PickerRecord:
    """Keep the ids that were offered, in reading order: every question's first core
    section, then the second ones, and so on; supporting sections after all core ones."""
    known = {f"{a.key}-{s.number}": (a, s.number) for a in contents for s in a.offered}
    known |= {i: (a, f"{_label(a.schedules.schedules[k - 1])}, {a.split[k].word} {n}") for a in contents for i, k, n, _ in a.entries}
    order = {q.question_id.upper(): (_PRIORITY[q.priority], n) for n, q in enumerate(plan.research_questions)}
    ranked: list[tuple[tuple, str, str, str]] = []
    refused: list[str] = []
    for p in picks.picks:
        qid = p.question_id.strip().upper()
        for level, ids in (("core", p.core), ("supporting", p.supporting)):
            for n, raw in enumerate(ids):
                pick_id = raw.strip().strip("[]").upper()
                if pick_id not in known or qid not in order:
                    refused.append(raw)
                    continue
                ranked.append(((level != "core", n, order[qid]), pick_id, qid, level))
    chosen: dict[str, PickedSection] = {}
    ids = {q.question_id.upper(): q.question_id for q in plan.research_questions}
    for _, pick_id, qid, level in sorted(ranked):
        if pick_id in chosen:
            if ids[qid] not in chosen[pick_id].question_ids:
                chosen[pick_id].question_ids.append(ids[qid])
            continue
        act, section = known[pick_id]
        chosen[pick_id] = PickedSection(pick_id=pick_id, act_name=act.name, section=section, question_ids=[ids[qid]], level=level)
    return record.model_copy(update={"picked": list(chosen.values()), "not_on_the_list": list(dict.fromkeys(refused))})


def picks_by_words(plan: ResearchPlan, contents: Sequence[ActContents]) -> SectionPicks:
    """Without the model: for each question the sections, of all Acts together, that share
    the most words with it. Schedule entries that match the plan are read too, as supporting."""
    act_of = {id(s): act for act in contents for s in act.offered}
    sections = [s for act in contents for s in act.offered]
    entries = []
    for act in contents:
        ids = {(k, n): i for i, k, n, _ in act.entries}
        for k, split in act.split.items():
            entries += [ids[k, e.number] for e in pick_entries(split, plan_words(plan, act.plan_act)) if (k, e.number) in ids]
    picks = []
    for n, q in enumerate(plan.research_questions):
        words = _word_stems(_words(q.question, set()))
        best = rank_sections(sections, words)[:WORD_PICKS] if words else []
        picks.append(QuestionPicks(question_id=q.question_id, core=[f"{act_of[id(s)].key}-{s.number}" for s in best],
                                   supporting=[] if n else entries))
    return SectionPicks(picks=picks)


def best_by_words(plan: ResearchPlan, contents: Sequence[ActContents]) -> list[PickedSection]:
    """The sections whose words fit the questions best, all questions together: one that is a fair
    match for four of them comes before one that is the best match for a single one."""
    act_of = {id(s): act for act in contents for s in act.offered}
    sections = [s for act in contents for s in act.offered]
    points: dict[int, float] = {}
    questions: dict[int, list[str]] = {}
    for q in plan.research_questions:
        if words := _word_stems(_words(q.question, set())):
            for rank, s in enumerate(rank_sections(sections, words)[:25]):
                points[id(s)] = points.get(id(s), 0) + 1 / (rank + 5)
                if rank < 10:
                    questions.setdefault(id(s), []).append(q.question_id)
    best = sorted((s for s in sections if id(s) in questions), key=lambda s: -points[id(s)])[:ADDED_FROM]
    return [PickedSection(pick_id=f"{act_of[id(s)].key}-{s.number}", act_name=act_of[id(s)].name, section=s.number,
                          question_ids=questions[id(s)], level="supporting") for s in best]


def section_result(act: ActContents, section: StoredSection, **more) -> StatuteRetrievalResult:
    limits = []
    if act.stored.stale:
        limits.append(f"India Code did not answer; this is a copy saved on {act.stored.retrieved_at:%d %B %Y}.")
    if section.marked_repealed:
        limits.append("India Code marks this section as repealed.")
    if "^" in section.text:
        limits.append("^n markers show amended text; see footnotes for the amending Acts.")
    return StatuteRetrievalResult(
        requested_act=act.name, requested_section=section.number, retrieval_status="retrieved", source_identified=True,
        message=f"Section {section.number} from India Code, read on {act.stored.retrieved_at:%d %B %Y}.",
        act_name=act.title, act_id=act.act_id, section_number=section.number, section_title=section.title,
        text=section.text, footnotes=section.footnotes, jurisdiction="CENTRAL", source_institution="India Code",
        source_url=section.source_url, retrieved_at=act.stored.retrieved_at, limitations=limits + STANDARD_LIMITATIONS, **more)


def schedule_notices(contents: Sequence[ActContents], shown: Sequence[str], chosen_by: str) -> list[ScheduleNotice]:
    """What was done with each Schedule of the Acts read. `shown`: pick ids."""
    notices = []
    for act in contents:
        if act.schedules is None:
            notices.append(ScheduleNotice(act_name=act.title, act_id=act.act_id, title="Schedules", source_url="",
                                          outcome="unavailable", note="India Code did not answer."))
            continue
        for k, schedule in enumerate(act.schedules.schedules, start=1):
            if is_repealed(schedule.text):
                continue
            split = act.split.get(k)
            entries = [n for i, s, n, _ in act.entries if s == k and i in shown]
            notices.append(ScheduleNotice(
                act_name=act.title, act_id=act.act_id, title=schedule.title, source_url=schedule.pdf_url or schedule.source_url,
                outcome="shown" if entries else "none_matched" if split else "not_read", entry_word=split.word if split else "",
                entries=len(split.entries) if split else 0, shown=entries, chosen_by=chosen_by))
    return notices


def picked_retrieval(plan: ResearchPlan, contents: Sequence[ActContents], record: PickerRecord,
                     most: int = MAX_PICKED) -> RetrievalRun:
    """The sections the user named, then the picked ones, with their texts: `most` in all,
    but never fewer than the user named. If the model picked, up to MAX_ADDED more that
    share the most words with the questions."""
    by_key = {a.key: a for a in contents}
    by_name = {lookup_key(a.plan_act, None)[0]: a for a in contents} | {lookup_key(a.name, None)[0]: a for a in contents}
    outcomes: list[LookupOutcome] = []
    skipped: list[SkippedLookup] = []
    seen: set[tuple[str, str]] = set()
    origin = "section_picker" if record.chosen_by == "model" else "word_match"
    picked = {(by_key[p.pick_id.split("-")[0]].act_id, p.section): p for p in record.picked}

    def add(act: ActContents, section: str, origin: str, result: StatuteRetrievalResult, priority: str) -> None:
        if (act.act_id, section) not in seen:
            seen.add((act.act_id, section))
            outcomes.append(LookupOutcome(result=result, lookup=QueuedLookup(
                position=len(outcomes) + 1, act_name=result.requested_act, section=result.requested_section, origin=origin,
                act_id=act.act_id, priority=priority)))

    for i in sorted(user_explicit_leads(plan)):
        lead = plan.provision_leads[i]
        act = by_name.get(lookup_key(lead.act, None)[0])
        if act is None or lookup_key(act.plan_act, None) != lookup_key(act.name, None):
            # Not loaded, or repealed: the number belongs to the old Act, not to the new one.
            skipped.append(SkippedLookup(act_name=lead.act, section=lead.section, origin="user_explicit",
                                         reason="the text of this Act could not be read on India Code"))
            continue
        number = StatuteRetrievalInput(act_name=lead.act, section=lead.section).section_base
        section = next((s for s in act.stored.sections if s.number == number), None)
        result = (section_result(act, section) if section is not None else StatuteRetrievalResult(
            requested_act=lead.act, requested_section=lead.section, retrieval_status="section_not_found",
            source_identified=True, message=f"India Code has no section {number} for this Act."))
        more = {"requested_act": lead.act, "requested_section": lead.section}
        if also := picked.get((act.act_id, number)):
            more["for_questions"] = also.question_ids
        add(act, number, "user_explicit", result.model_copy(update=more),
            "named by the user")
    for p in record.picked:
        act = by_key[p.pick_id.split("-")[0]]
        if (act.act_id, p.section) in seen:
            continue
        if len(outcomes) >= most:
            skipped.append(SkippedLookup(act_name=p.act_name, section=p.section, origin=origin,
                                         reason=f"chosen from the contents list, but over the limit of {most} sections"))
            continue
        more = {"selected_by": origin, "for_questions": p.question_ids, "plan_act": act.plan_act}
        why = f"{p.level} for {', '.join(p.question_ids)}"
        if m := re.fullmatch(r"A\d+-S(\d+)-(\d+)", p.pick_id):
            k, n = int(m.group(1)), int(m.group(2))
            split, schedule = act.split[k], act.schedules.schedules[k - 1]
            result = _result(act.name, act.title, act.act_id, p.section, schedule, split, split.entries[n - 1],
                             act.schedules.retrieved_at, act.schedules.stale)
            add(act, p.section, origin, result.model_copy(update=more), why)
        else:
            section = next(s for s in act.stored.sections if s.number == p.section)
            add(act, p.section, origin, section_result(act, section, **more), why)
    added: list[PickedSection] = []
    for p in best_by_words(plan, contents) if record.picked and record.chosen_by == "model" else []:
        act = by_key[p.pick_id.split("-")[0]]
        if len(added) == MAX_ADDED or (act.act_id, p.section) in seen:
            continue
        # The model may have picked it too, but over the limit: then it is the model's choice.
        by_model = picked.get((act.act_id, p.section))
        skipped = [k for k in skipped if (k.act_name, k.section) != (p.act_name, p.section)]
        by = "section_picker" if by_model else "word_match"
        p = by_model or p
        section = next(s for s in act.stored.sections if s.number == p.section)
        add(act, p.section, by, section_result(act, section, selected_by=by, for_questions=p.question_ids, plan_act=act.plan_act),
            f"shares many words with {', '.join(p.question_ids)}")
        added.append(p)
    record = record.model_copy(update={"added": added})
    return RetrievalRun(queue=RetrievalQueue(lookups=[o.lookup for o in outcomes], skipped=skipped, max_lookups=most),
                        outcomes=outcomes, schedules=schedule_notices(contents, [p.pick_id for p in record.picked if (
                            by_key[p.pick_id.split("-")[0]].act_id, p.section) in seen], record.chosen_by), picker=record)


def choose_sections(plan: ResearchPlan, resolved: Sequence[ResolvedAct], store: ActStore, calls: LLMCallBudget,
                    llm: BaseLLM | None = None, replacements: Callable[[str], list[ActReplacement]] | None = None,
                    ) -> RetrievalRun:
    """Load the plan's Acts, let the model choose, read what was chosen. If the model cannot
    choose, code does (picks_by_words) and the record says so, and why."""
    contents, record = load_contents(plan, resolved, store, replacements)
    if not contents:
        return picked_retrieval(plan, contents, record.model_copy(update={"problem": "none of the Acts named in the plan could be read"}))
    try:
        run = picked_retrieval(plan, contents, accept_picks(plan, contents, ask_picker(llm or create_picker_llm(), plan, contents, calls), record))
        if run.results:
            return run
        problem = "the model found no fitting section in the lists"
    except LLMStopped as stopped:
        problem = EXPLANATIONS[stopped.failure.kind]
    record = record.model_copy(update={"chosen_by": "words", "problem": problem})
    return picked_retrieval(plan, contents, accept_picks(plan, contents, picks_by_words(plan, contents), record))
