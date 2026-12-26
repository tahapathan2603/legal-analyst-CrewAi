"""A Schedule's numbered entries as evidence: "Limitation Act, 1963, Schedule, article 19".

India Code extracted the text from a PDF, so a table arrives as lines, with page numbers,
repeated column headings and footnotes in between. split_schedule() removes those and
returns the entries, or None if anything does not add up: a gap in the numbering, a
number it cannot place, an entry far too long. A Schedule that is not understood is
reported as not read. It is never shown half understood.

Which entries are shown is decided by shared words (pick_entries), which can miss: the
report always says how many entries there are and which were shown.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from src.legislation.store import ActStore, StoredSchedule, StoreUnavailable
from src.schemas.discovery import ScheduleNotice
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import LookupOutcome, QueuedLookup
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.provision_discovery import _words, act_question_words
from src.tools.india_code import STANDARD_LIMITATIONS

MIN_ENTRIES = 3
MAX_ENTRY_CHARS = 2000
MAX_SHOWN = 5  # entries are short: five are about 200 tokens
TELLING = 1 / 50  # a word used by at most this share of the entries ("libel") is enough on its own
_ENTRY = re.compile(r"(\d{1,3})\.\s+(?=\S)")
_HEADING = re.compile(r"^(?:\w+ DIVISION|PART\s+[IVXLC\d]+|PART [A-Z])\b\s*(?:[.—–-]|$)")
_FOOTNOTE = re.compile(r"^(\d{1,2})\. (?:Subs|Ins|Added|Omitted|Rep|The words?|Certain words|Clause|Entry)\b")
_REPEALED = re.compile(r"\bRep(?:ealed)?\.? by\b", re.IGNORECASE)
EXTRACTED = ("Text taken by India Code from a PDF table: the columns run on without a break. "
             "Compare it with the official PDF.")


@dataclass
class Entry:
    number: int
    text: str
    headings: list[str] = field(default_factory=list)  # "FIRST DIVISION—SUITS", "PART II.—..."
    footnotes: list[str] = field(default_factory=list)


@dataclass
class SplitSchedule:
    title: str  # the words before the first entry
    columns: str  # the column headings, if the pages repeat them
    word: str  # what the Schedule calls an entry: "article" or "item"
    entries: list[Entry]


def is_repealed(text: str | None) -> bool:
    """"SCHEDULE. [Enactments repealed]. Rep. by Act 12 of 1891": nothing left to read."""
    return bool(text) and len(text) < 400 and bool(_REPEALED.search(text))


def split_schedule(text: str) -> SplitSchedule | None:
    lines = [" ".join(l.split()) for l in text.replace("\f", "\n").split("\n")]
    lines = [l for l in lines if l]
    repeated = [l for l, n in Counter(lines).most_common() if n >= 3 and len(l.split()) >= 5]
    columns = repeated[0] if repeated else ""
    entries: list[Entry] = []
    title, headings, footnotes = [], [], []
    page = None
    in_heading = False
    i = 0
    while i < len(lines):
        line = lines[i]
        # the column headings again, on one line or wrapped over several
        if columns and (n := next((n for n in range(1, 5) if " ".join(lines[i:i + n]) == columns), 0)):
            i += n
            continue
        i += 1
        if re.fullmatch(r"\d{1,3}", line) and (int(line) == page + 1 if page is not None else i == 1 or (
                bool(columns) and lines[i:i + 1] == [columns])):
            page = int(line)
            continue
        if _FOOTNOTE.match(line):
            if not re.search(r"\)\.?$|\.\)$", line):
                return None  # it may go on in the next line, which would be read as law
            footnotes.append(line)
            continue
        if _HEADING.match(line):
            # a Division starts its own Parts
            headings = [line] if "DIVISION" in line or not headings else [h for h in headings if "DIVISION" in h] + [line]
            in_heading = True
            continue
        if (m := _ENTRY.match(line)) and int(m.group(1)) == len(entries) + 1:
            entries.append(Entry(int(m.group(1)), line, list(headings)))
        elif re.match(r"\d{1,3}\. [A-Z]", line):
            return None  # a number out of turn: an entry was missed, or this is not an entry
        elif not entries:
            title.append(line)
        elif in_heading:
            return None  # words after a heading that belong to no entry
        else:
            entries[-1].text += " " + line
        in_heading = False
        current = entries[-1] if entries else None
        for note in footnotes[:] if current else []:
            marker = _FOOTNOTE.match(note).group(1)
            if re.search(rf"(?<![\d^]){marker}\[", current.text):
                current.text = re.sub(rf"(?<![\d^]){marker}\[", f"^{marker}[", current.text, count=1)
                current.footnotes.append(note)
                footnotes.remove(note)
    if len(entries) < MIN_ENTRIES or footnotes or any(len(e.text) > MAX_ENTRY_CHARS for e in entries):
        return None
    word = "article" if re.search(r"\bthis article\b", " ".join(e.text for e in entries), re.IGNORECASE) else "item"
    return SplitSchedule(" ".join(title), columns, word, entries)


def pick_entries(split: SplitSchedule, words: Iterable[str], limit: int = MAX_SHOWN) -> list[Entry]:
    """The entries sharing the most telling words: a word few entries use counts for more.
    One shared word is not enough, unless hardly any entry uses it. Words of the column
    headings and the title ("period", "suit") describe every entry, so they say nothing."""
    generic = set(_words(f"{split.columns} {split.title}", set()))
    patterns = [re.compile(rf"\b{re.escape(w)}\w*", re.IGNORECASE) for w in dict.fromkeys(words) if w not in generic]
    hits = [[bool(p.search(e.text)) for p in patterns] for e in split.entries]
    used_by = [sum(column) for column in zip(*hits)]
    scored = []
    for entry, row in zip(split.entries, hits):
        shared = [math.log(len(split.entries) / n) for hit, n in zip(row, used_by) if hit]
        if len(shared) >= 2 or any(hit and n <= TELLING * len(split.entries) for hit, n in zip(row, used_by)):
            scored.append((-sum(shared) / (1 + len(entry.text) / 600), entry.number, entry))
    return [e for _, _, e in sorted(scored)[:limit]]


def plan_words(plan: ResearchPlan, act_name: str) -> list[str]:
    """What the user said, then the plan's questions about this Act, without its name."""
    name = set(_words(act_name, set()))
    return _words(" ".join([plan.original_query, *plan.facts_provided]), name) + [
        w for words in act_question_words(plan, act_name).values() for w in words]


def schedule_evidence(plan: ResearchPlan, acts: dict[str, tuple[str, str]], store: ActStore,
                      first_position: int) -> tuple[list[LookupOutcome], list[ScheduleNotice]]:
    """`acts`: act_id -> (the plan's name for the Act, its official title). Returns the
    entries to show, as lookups, and for every Schedule what was done with it."""
    outcomes: list[LookupOutcome] = []
    notices: list[ScheduleNotice] = []
    for act_id, (name, title) in acts.items():
        try:
            stored = store.schedules(act_id)
        except StoreUnavailable as error:
            notices.append(ScheduleNotice(act_name=title, act_id=act_id, title="Schedules", source_url="",
                                          outcome="unavailable", note=str(error)))
            continue
        for schedule in stored.schedules:
            if is_repealed(schedule.text):
                continue
            split = split_schedule(schedule.text) if schedule.text else None
            picked = pick_entries(split, plan_words(plan, name)) if split else []
            notices.append(ScheduleNotice(
                act_name=title, act_id=act_id, title=schedule.title, source_url=schedule.pdf_url or schedule.source_url,
                outcome="shown" if picked else "none_matched" if split else "not_read",
                entry_word=split.word if split else "", entries=len(split.entries) if split else 0,
                shown=[e.number for e in picked]))
            for entry in picked:
                label = f"{_label(schedule)}, {split.word} {entry.number}"
                outcomes.append(LookupOutcome(
                    lookup=QueuedLookup(position=first_position + len(outcomes), act_name=name, section=label,
                                        origin="schedule_match", act_id=act_id,
                                        priority="shares words with the query and the plan's questions"),
                    result=_result(name, title, act_id, label, schedule, split, entry, stored.retrieved_at, stored.stale)))
    return outcomes, notices


def _label(schedule: StoredSchedule) -> str:
    return re.sub(r"^The\s+", "", schedule.title.title())  # "THE SCHEDULE" -> "Schedule"


def _result(name, title, act_id, label, schedule, split, entry, retrieved_at, stale) -> StatuteRetrievalResult:
    about = [*entry.headings] or [split.title[:200]]
    if split.columns:
        about.append(f"columns: {split.columns}")
    limits = [EXTRACTED, *STANDARD_LIMITATIONS]
    if stale:
        limits.insert(0, f"India Code did not answer; this is a copy saved on {retrieved_at:%d %B %Y}.")
    return StatuteRetrievalResult(
        requested_act=name, requested_section=label, retrieval_status="retrieved", source_identified=True,
        message=f"Read from the text India Code holds for this Schedule ({len(split.entries)} entries).",
        source_type="schedule", selected_by="schedule_match", act_name=title, act_id=act_id, section_number=label, section_title="; ".join(about),
        text=entry.text, footnotes=entry.footnotes, jurisdiction="CENTRAL", source_institution="India Code",
        source_url=schedule.source_url, web_url=schedule.pdf_url, retrieved_at=retrieved_at, limitations=limits)
