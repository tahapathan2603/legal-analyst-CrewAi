"""Which parts of a retrieved section the Legal Researcher is shown. Code only, no LLM.

Phase 8 showed why this matters: RERA s.19 was retrieved in full, but Task 2 was
given its first 951 of 3,216 characters, which ended before sub-section (4),
the refund right. The model then said the retrieved provisions contained no
refund clause. Retrieval success is not evidence completeness.

The approach is deterministic and explainable:

  1. The section is parsed into blocks (src/tasks/statute_structure.py): each
     sub-section with its clauses, closing words, provisos and explanations;
     or the operative text as one block; illustrations; state amendments.
  2. Blocks are scored by the Act's own search terms (the same words that found
     the section, taken from the plan by code). Operative blocks always come
     before illustrations and state amendments.
  3. Whole blocks are shown, in document order, until the section's share of
     the text budget is used. A relevant block that does not fit is shown by
     its clause groups (opening words and closing words always included, so a
     clause is never shown without its chapeau or the proviso that qualifies
     it). Nothing is shown unless it is a verbatim slice of the section text.
     In a list of definitions only the terms that matter are shown
     (definition_terms): those the questions use, then those the other sections use.
  4. Everything not shown is named (sub-section numbers, clause letters), so
     the researcher knows exactly what it has not seen, and the guardrail can
     hold it to that.

Where the numbering is not understood, the text is shown from the start with
a character count, as before, and the structure is reported as unknown.

The budget is shared between sections in two passes (allocate_evidence_budget):
first the material that matches the plan, fairly; then whatever is left over,
so short or wholly relevant sections are still shown whole when they fit.
"""

import re
from dataclasses import dataclass, field

from src.tasks.statute_structure import Block, ClauseGroup, SectionStructure, Unit, compact_labels, parse_section

MIN_USEFUL_CHARS = 80  # a share smaller than this cannot show a meaningful unit
UNMATCHED_FLOOR_CHARS = 600  # first-pass share of a section that matches no term
PASSAGE_CHARS = 700  # a longer block is offered for citation in its natural parts
MAX_DEFINITIONS = 3  # of one Act
# Set aside for them before the sections share the rest. In a fair share of twelve, "employee" fitted
# and "worker", who alone has the rights of the Code, did not: worse than showing neither.
DEFINITION_CHARS = 2500
# The labour codes of 2019 and 2020 say "worker" where the Acts they replaced said "workman".
_SAME_WORD = {"worker": r"work(?:er|m[ae]n)"}
_ACT_NAME = re.compile(r"\b(?:[A-Z][\w’'-]*[ ,]+(?:(?:and|of|for|the|in|to|at)[ ]+)*)+(?:Act|Code)\b")
_BELONGS_TO_PREVIOUS = ("proviso", "exception", "explanation", "clause", "subclause", "item")


def _term_pattern(term: str) -> re.Pattern[str]:
    """A term matches a word starting with it ('refund' matches
    'refunds'), close to India Code's own light stemming."""
    return re.compile(rf"\b{re.escape(term)}\w*", re.IGNORECASE)


def matched_terms(text: str, terms: list[str]) -> list[str]:
    return [t for t in terms if _term_pattern(t).search(text)]


def cut_text(text: str, limit: int) -> tuple[str, bool]:
    """Return (text to show, whether it is complete). Cuts at a line break where
    possible, so a clause or illustration is not chopped mid-sentence."""
    if len(text) <= limit:
        return text, True
    cut = text[:limit]
    line_break = cut.rfind("\n")
    if line_break > limit * 0.6:
        cut = cut[:line_break]
    return cut.rstrip(), False


def _unit_passages(label: str, units: list[Unit]) -> list[tuple[str, str]]:
    """Paragraphs as separate passages; a proviso, exception, explanation or clause
    stays with the paragraph it belongs to, so it is never cited without it."""
    groups: list[list[Unit]] = []
    for unit in units:
        if groups and unit.kind in _BELONGS_TO_PREVIOUS:
            groups[-1].append(unit)
        else:
            groups.append([unit])
    if len(groups) == 1:
        return [(label, "\n".join(u.text for u in units))]
    return [(f"{label}, paragraph {n}", "\n".join(u.text for u in g)) for n, g in enumerate(groups, start=1)]


def block_pieces(block: Block) -> list[tuple[str, ClauseGroup | None, str]]:
    """(label, clause group or None, text) of a block's parts in document order, each
    one unbroken. Words that follow the clauses are usually at the end, but some
    sections (Transfer of Property Act s. 58) put a paragraph between clauses, so the
    order is taken from the units, never assumed."""
    owner = {id(u): g for g in block.children for u in g.units}
    pieces: list[tuple[ClauseGroup | None, list[Unit]]] = []
    for unit in block.units:
        group = owner.get(id(unit))
        if pieces and pieces[-1][0] is group:
            pieces[-1][1].append(unit)
        else:
            pieces.append((group, [unit]))
    out = []
    for n, (group, units) in enumerate(pieces):
        label = group.label if group is not None else (
            f"opening words of {block.label}" if n == 0 else f"closing words of {block.label}" if n == len(pieces) - 1
            else f"further words of {block.label}")
        out.append((label, group, "\n".join(u.text for u in units)))
    return out


def block_passages(block: Block) -> list[tuple[str, str]]:
    """(label, text) of the citable passages of a block shown whole. Each is one
    unbroken slice of the section. Short blocks are one passage; longer ones are
    split at the statute's own boundaries."""
    if block.chars <= PASSAGE_CHARS:
        return [(block.label, block.text)]
    if not block.children:
        return _unit_passages(block.label, block.units)
    return [(label, text) for label, _, text in block_pieces(block)]


@dataclass
class SelectedEvidence:
    """What Task 2 is shown of one section, and exactly what it is not shown."""

    shown_text: str = ""  # the statutory text shown: verbatim slices joined by line breaks
    runs: tuple[str, ...] = ()  # contiguous passages; a quote must lie within one
    rendered: str = ""  # for the prompt: the runs, with "[not shown: ...]" between them
    # The same, piece by piece in document order: ("text", label, verbatim passage)
    # or ("gap", labels not shown, ""). Every text piece is a passage a finding can cite.
    parts: list[tuple[str, str, str]] = field(default_factory=list)
    included: list[str] = field(default_factory=list)  # labels shown whole
    omitted: list[str] = field(default_factory=list)  # labels not shown at all
    cut: list[str] = field(default_factory=list)  # labels shown only from their start
    complete: bool = False
    total_chars: int = 0
    shown_chars: int = 0
    matched_terms: list[str] = field(default_factory=list)  # terms found in the text shown
    question_ids: list[str] = field(default_factory=list)  # plan questions the shown text speaks to
    reason: str = ""  # why these parts, in code's words
    structure_known: bool = True
    omitted_relevant_chars: int = 0  # operative parts not shown that match a term: still wanted

    @property
    def coverage(self) -> str:
        return "complete" if self.complete else "partial"

    def summary(self) -> str:
        """One line for the prompt and diagnostics."""
        if self.complete:
            return f"complete: the whole section ({self.total_chars} characters)"
        parts = [f"partial: {self.shown_chars} of {self.total_chars} characters"]
        if self.included:
            parts.append("shown: " + compact_labels(self.included))
        if self.cut:
            parts.append("shown only from the start: " + compact_labels(self.cut))
        parts.append("NOT shown: " + (compact_labels(self.omitted) if self.omitted else "nothing else"))
        return " | ".join(parts)


class _Builder:
    """Collects the shown passages in document order and renders them."""

    def __init__(self) -> None:
        self.parts: list[tuple[str, str, str]] = []

    def text(self, passages: list[tuple[str, str]]) -> None:
        self.parts += [("text", label, piece) for label, piece in passages if piece]

    def gap(self, labels: list[str]) -> None:
        if labels:
            self.parts.append(("gap", compact_labels(labels), ""))

    def fill(self, evidence: SelectedEvidence) -> None:
        runs, current, rendered = [], [], []
        for kind, label, piece in self.parts:
            if kind == "text":
                current.append(piece)
                rendered.append(piece)
            else:
                if current:
                    runs.append("\n".join(current))
                    current = []
                rendered.append(f"[not shown: {label}]")
        if current:
            runs.append("\n".join(current))
        evidence.parts = self.parts
        evidence.shown_text, evidence.runs, evidence.rendered = "\n".join(runs), tuple(runs), "\n".join(rendered)


def _score(block_text: str, terms: list[str]) -> list[str]:
    return matched_terms(block_text, terms)


def _block_terms(block: Block, terms: list[str]) -> list[str]:
    """A definition counts for what it defines, not for the words it is written with."""
    return [t for t in terms if t == block.term] if block.kind == "definition" else _score(block.text, terms)


def definition_terms(text: str, questions: str, other_sections: str) -> list[str]:
    """The defined terms to show of a list of definitions, most wanted first: those the user's
    query and questions use most, then those the Act's other sections use most. [] if `text`
    is not a list of definitions. "Industrial Disputes Act" does not ask what a dispute is."""
    terms = list(dict.fromkeys(b.term for b in parse_section(text or "").blocks if b.kind == "definition"))
    questions = _ACT_NAME.sub(" ", questions)

    def uses(term: str, where: str) -> int:
        return len(re.findall(rf"\b(?:{_SAME_WORD.get(term.lower(), re.escape(term))})(?:s|es)?\b", where, re.IGNORECASE))

    wanted = [(uses(t, questions), uses(t, other_sections), t) for t in terms]
    return [t for q, o, t in sorted(wanted, key=lambda w: (-w[0], -w[1])) if q or o][:MAX_DEFINITIONS]


def _select_children(block: Block, terms: list[str], limit: int) -> tuple[list[ClauseGroup], list[str]]:
    """Clause groups of a block that fit in `limit` (after its lead and tail),
    best matched first; returns (groups shown, labels not shown)."""
    fixed = sum(len(u.text) + 1 for u in block.lead + block.tail)
    remaining = limit - fixed
    ranked = sorted(enumerate(block.children), key=lambda e: (-len(_score(e[1].text, terms)), e[0]))
    shown: set[int] = set()
    for index, group in ranked:
        size = len(group.text) + 1
        if size <= remaining:
            shown.add(index)
            remaining -= size
    return ([g for i, g in enumerate(block.children) if i in shown],
            [g.label for i, g in enumerate(block.children) if i not in shown])


def select_evidence(text: str, terms: list[str], limit: int,
                    question_words: dict[str, list[str]] | None = None) -> SelectedEvidence:
    """The parts of `text` to show within `limit` characters, chosen as the
    module docstring describes. `terms` are the Act's search terms;
    `question_words` (question_id -> words) links the result to plan questions."""
    text = (text or "").strip("\n")
    evidence = SelectedEvidence(total_chars=len(text))
    if not text:
        evidence.reason = "no text"
        return evidence
    structure = parse_section(text)
    evidence.structure_known = structure.reliable
    all_terms = _score(text, terms)

    if len(text) <= limit:
        evidence.shown_text, evidence.runs, evidence.rendered = text, (text,), text
        evidence.parts = [("text", label, piece) for b in structure.blocks for label, piece in block_passages(b)]
        evidence.included = [b.label for b in structure.blocks]
        evidence.complete, evidence.shown_chars = True, len(text)
        evidence.reason = "the whole section fits"
    elif not structure.reliable or (len(structure.blocks) == 1 and not structure.blocks[0].children):
        shown, _ = cut_text(text, limit)
        evidence.shown_text, evidence.runs, evidence.rendered = shown, (shown,), shown
        evidence.parts = [("text", "the start of the section", shown)]
        evidence.cut = [structure.blocks[0].label] if structure.blocks else ["the section text"]
        evidence.omitted = [f"the rest of the text after the first {len(shown)} characters"]
        evidence.shown_chars = len(shown)
        evidence.reason = (("the sub-section numbering was not understood, so " if not structure.reliable else
                            "the section is a single block too long for its share, so ")
                           + f"the first {len(shown)} of {len(text)} characters are shown")
    else:
        _select_blocks(structure, terms, limit, evidence)

    evidence.matched_terms = _score(evidence.shown_text, terms)
    if question_words:
        evidence.question_ids = [
            qid for qid, words in question_words.items()
            if any(w.startswith(t) or t.startswith(w) for t in evidence.matched_terms for w in words)
        ]
    if all_terms and not evidence.complete:
        evidence.reason += f"; terms matched in the text shown: {', '.join(evidence.matched_terms) or 'none'}"
    return evidence


def _select_blocks(structure: SectionStructure, terms: list[str], limit: int, evidence: SelectedEvidence) -> None:
    blocks = structure.blocks
    scores = {i: _block_terms(b, terms) for i, b in enumerate(blocks)}
    defined = any(b.kind == "definition" and scores[i] for i, b in enumerate(blocks))
    # chapeau first; then operative blocks, better matched first; then illustrations
    # and state amendments in document order (examples read in sequence, and
    # keyword matches say little about which example helps)
    order = sorted(range(len(blocks)), key=lambda i: (
        blocks[i].kind != "chapeau", not blocks[i].operative, -len(scores[i]) if blocks[i].operative else 0,
        terms.index(scores[i][0]) if blocks[i].kind == "definition" and scores[i] else 0, i))
    remaining = limit
    shown_whole: set[int] = set()
    shown_part: dict[int, tuple[str, list[ClauseGroup], list[str]]] = {}  # index -> (mode, groups, omitted labels)
    for i in order:
        if remaining < MIN_USEFUL_CHARS:
            break
        block = blocks[i]
        if defined and block.kind == "definition" and not scores[i]:
            continue  # sixty definitions nobody asked about would only use up the room
        size = block.chars + 1
        nothing_yet = not shown_whole and not shown_part
        if size <= remaining:
            shown_whole.add(i)
            remaining -= size
        elif block.children and (scores[i] or nothing_yet):
            groups, left_out = _select_children(block, terms, remaining)
            if groups or len(left_out) < len(block.children):
                used = sum(len(u.text) + 1 for u in block.lead + block.tail) + sum(len(g.text) + 1 for g in groups)
                if used <= remaining:
                    shown_part[i] = ("groups", groups, left_out)
                    remaining -= used
        elif nothing_yet and (scores[i] or block.kind == "chapeau"):
            shown_part[i] = ("cut", [], [])  # nothing else is shown yet: at least its start
            remaining = 0
    if not shown_whole and not shown_part:  # nothing fitted: the start of the first operative block
        first = next((i for i, b in enumerate(blocks) if b.operative), 0)
        shown_part[first] = ("cut", [], [])

    builder = _Builder()
    pending_gap: list[str] = []
    for i, block in enumerate(blocks):
        if i in shown_whole:
            builder.gap(pending_gap)
            pending_gap = []
            builder.text(block_passages(block))
            evidence.included.append(block.label)
        elif i in shown_part:
            builder.gap(pending_gap)
            pending_gap = []
            mode, groups, left_out = shown_part[i]
            if mode == "cut":
                shown, _ = cut_text(block.text, limit)
                builder.text([(f"the start of {block.label}", shown)])
                evidence.cut.append(block.label)
                evidence.omitted.append(f"the rest of {block.label} after its first {len(shown)} characters")
            else:
                shown_groups = {id(g) for g in groups}
                gap: list[str] = []
                for label, group, piece in block_pieces(block):
                    if group is None or id(group) in shown_groups:
                        builder.gap(gap)
                        gap = []
                        builder.text([(label, piece)])
                        if group is not None:
                            evidence.included.append(label)
                    else:
                        gap.append(label)
                builder.gap(gap)
                evidence.omitted.extend(left_out)
                if block.lead or block.tail:
                    evidence.included.append(f"the opening and closing words of {block.label}")
        else:
            pending_gap.append(block.label)
            evidence.omitted.append(block.label)
    builder.gap(pending_gap)
    if defined:  # not sixty labels
        others = [l for l in evidence.omitted if not l.startswith("the definition of ")]
        if hidden := len(evidence.omitted) - len(others):
            evidence.omitted = [*others, f"{hidden} other definitions"]
        builder.parts = [(k, re.sub(r'the definition of "[^"]*"(?:; the definition of "[^"]*")*', "other definitions", l) if k == "gap" else l, t)
                         for k, l, t in builder.parts]
    builder.fill(evidence)
    evidence.shown_chars = len(evidence.shown_text)
    evidence.complete = not evidence.omitted
    evidence.omitted_relevant_chars = sum(
        b.chars for i, b in enumerate(blocks) if b.operative and scores[i] and i not in shown_whole and i not in shown_part)
    matched_labels = [blocks[i].label for i in sorted(shown_whole | set(shown_part)) if scores[i]]
    evidence.reason = (f"parts matching the plan's terms were chosen first ({compact_labels(matched_labels)})"
                       if matched_labels else "no part matched the plan's terms; shown from the start")


def allocate_text_budget(lengths: list[int], budget: int) -> list[int]:
    """Share `budget` characters fairly: short entries are satisfied in full, and
    what they leave over goes to the longer ones."""
    allocation = [0] * len(lengths)
    remaining = max(0, budget)
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for position, i in enumerate(order):
        share = remaining // (len(lengths) - position)
        allocation[i] = max(0, min(lengths[i], share))
        remaining -= allocation[i]
    return allocation


def allocate_evidence_budget(wanted: list[int], totals: list[int], budget: int) -> list[int]:
    """Two passes: first the material each section needs (`wanted`: its relevant
    parts, or a floor for a section matching nothing), fairly; then the rest of
    every section shares what is left, fairly. Never more than a section's total."""
    wanted = [min(w, t) for w, t in zip(wanted, totals)]
    first = allocate_text_budget(wanted, budget)
    second = allocate_text_budget([t - a for t, a in zip(totals, first)], budget - sum(first))
    return [a + b for a, b in zip(first, second)]


def relevant_chars(text: str, terms: list[str]) -> int:
    """Characters of the operative blocks that match a term (plus opening words),
    for the first allocation pass; a floor if nothing matches."""
    structure = parse_section(text or "")
    if not structure.reliable:
        return min(len(text), UNMATCHED_FLOOR_CHARS)
    chars = sum(b.chars + 1 for b in structure.blocks
                if b.kind == "chapeau" or (b.operative and _block_terms(b, terms)))
    return chars if chars else min(len(text), UNMATCHED_FLOOR_CHARS)


def prepare_evidence(sections: list[tuple[str, list[str], dict[str, list[str]] | None]], budget: int,
                     passes: int = 3) -> list[SelectedEvidence]:
    """Select evidence for several sections sharing `budget` characters.
    Each entry is (text, act terms, question words). Allocation is refined up
    to `passes` times so that what a section leaves unused goes to the others."""
    texts = [s[0] or "" for s in sections]
    totals = [len(t) for t in texts]
    wanted = [relevant_chars(t, s[1]) for t, s in zip(texts, sections)]
    first = [min(w, DEFINITION_CHARS) if any(b.kind == "definition" for b in parse_section(t).blocks) else 0
             for w, t in zip(wanted, texts)]
    if sum(first) > budget // 2:
        first = [f * (budget // 2) // sum(first) for f in first]
    rest = allocate_evidence_budget([w - f for w, f in zip(wanted, first)], [t - f for t, f in zip(totals, first)], budget - sum(first))
    limits = [f + r for f, r in zip(first, rest)]
    selected = [select_evidence(t, s[1], l, s[2]) for t, s, l in zip(texts, sections, limits)]
    for _ in range(passes - 1):
        used = [e.shown_chars for e in selected]
        spare = budget - sum(used)
        incomplete = [i for i, e in enumerate(selected) if not e.complete]
        if spare < MIN_USEFUL_CHARS or not incomplete:
            break
        changed = False
        # Offer the whole spare to one section at a time (shares split fairly are
        # often too small to fit any unit): first those still missing a part that
        # matches the plan, then the section nearest completion.
        for i in sorted(incomplete, key=lambda i: (not selected[i].omitted_relevant_chars, totals[i] - used[i], i)):
            if spare < MIN_USEFUL_CHARS:
                break
            again = select_evidence(texts[i], sections[i][1], used[i] + spare, sections[i][2])
            if again.shown_chars > used[i]:
                spare -= again.shown_chars - used[i]
                selected[i], changed = again, True
        if not changed:
            break
    return selected
