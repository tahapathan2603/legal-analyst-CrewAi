"""An extracted document as text for the model: numbered blocks, in parts that fit into a request.

    [b0010] (a) Rs. 25,000 for each month, in advance ...

The ids are those of Phase 1, so an answer that names one can be traced. Nothing is shortened. A
document that is too long for one request is read in parts, cut where a new clause or heading
starts; a document that is too long for the parts allowed is read in part, and the caller is told
which blocks were not (`choose_parts`).
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from src.schemas.document import ExtractedBlock, ExtractedDocument, clean
from src.understanding.patterns import blanks, find_entities

CHARS_PER_TOKEN = 3.8  # English legal text on gpt-oss (measured in the research engine); other scripts need far more
PART_TOKENS = 2600  # document text in one request (src/tasks/document_understanding.py has the sum)
SAMPLE_TOKENS = 2400  # what the classification sees
MIN_FILL = 0.6  # a part may end early, at a heading, once it is this full


def estimated_tokens(text: str) -> int:
    other = sum(ord(c) > 0x2FF and not 0x2000 <= ord(c) <= 0x20CF for c in text)
    return int((len(text) - other) / CHARS_PER_TOKEN + other) + 1


def for_prompt(text: str) -> str:
    """Document text is data from outside. It cannot close the marks around it, and its links are
    broken: CrewAI downloads spreadsheets whose links it finds in a task (crewai/agent/spreadsheet_inputs.py)."""
    text = re.sub(r"<(/?)\s*document", r"(\1document", text, flags=re.IGNORECASE)
    return text.replace("://", ":// ")


def block_text(block: ExtractedBlock) -> str:
    # "Annual Interest Rate" and "12 % per annum" stand apart on the page: a wide gap is shown as |.
    text = re.sub(r"\s*\t\s*", " | ", block.text.strip()) if "\t" in block.text else ""
    text = block.clean_text.replace(clean(block.text), clean(text)) if text else block.clean_text
    if block.table:
        text = " // ".join(" | ".join("" if c is None else " ".join(c.split()) for c in row) for row in block.table.rows)
    for m in reversed(list(blanks(text))):
        text = f"{text[:m.start()]} ____ {text[m.end():]}"
    for change in block.tracked_changes:
        text += f" (tracked change, not yet accepted: \"{change.text.strip()}\" {change.kind})"
    return re.sub(r" {2,}", " ", text).strip()


def readable_blocks(document: ExtractedDocument) -> list[ExtractedBlock]:
    """Blocks with text. A header or footer that repeats on every page counts once."""
    seen, out = set(), []
    for block in document.blocks:
        if not block.text.strip():
            continue
        if block.content_type in ("header", "footer"):
            same = re.sub(r"\d+", "#", block.clean_text)
            if same in seen or not re.search(r"[^\W\d_]{4,}", re.sub(r"(?i)\bpage\b", "", same)):
                continue
            seen.add(same)
        out.append(block)
    return out


@dataclass(frozen=True)
class Part:
    number: int
    lines: tuple[tuple[str, str], ...]  # (block id, what the model sees)
    under: str = ""  # the heading it continues, if it starts in the middle of one
    text: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", "\n".join(line for _, line in self.lines))

    @property
    def block_ids(self) -> list[str]:
        return list(dict.fromkeys(i for i, _ in self.lines if i))


def _pieces(text: str, tokens: int) -> list[str]:
    """A block that is too long for one part, cut between sentences (or words, if it has none)."""
    if estimated_tokens(text) <= tokens:
        return [text]
    pieces, current = [], ""
    for chunk in re.split(r"(?<=[.;:])\s+|(?<= //)\s", text):
        for bit in [chunk] if estimated_tokens(chunk) <= tokens else re.findall(rf".{{1,{tokens}}}(?:\s|$)|.{{1,{tokens}}}", chunk):
            if current and estimated_tokens(f"{current} {bit}") > tokens:
                pieces.append(current)
                current = ""
            current = f"{current} {bit}".strip()
    return pieces + [current] if current else pieces


def _lines(document: ExtractedDocument, blocks: Sequence[ExtractedBlock], tokens: int) -> list[tuple[ExtractedBlock | None, str]]:
    """What the model sees of each block, and a note where a page is missing."""
    lost = sorted(p.page_number for p in document.pages if p.status in ("not_read", "failed"))
    out: list[tuple[ExtractedBlock | None, str]] = []
    for block in blocks:
        while lost and block.page_number and lost[0] < block.page_number:
            out.append((None, f"(Page {lost.pop(0)} could not be read. Its content is missing here.)"))
        kind = {"heading": "(heading) ", "table": "(table) ", "header": "(page header) ", "footer": "(page footer) ", "footnote": "(footnote) "}.get(block.content_type, "")
        kind += "(continues the block before) " if block.continues_id else ""
        for n, piece in enumerate(_pieces(for_prompt(block_text(block)), tokens - 40)):
            out.append((block, f"[{block.block_id}] {'(continued) ' if n else kind}{piece}"))
    return out + [(None, f"(Page {n} could not be read. Its content is missing here.)") for n in lost]


def _new_section(block: ExtractedBlock | None) -> bool:
    return block is not None and bool(block.content_type == "heading" or block.section_marker or (block.numbering and block.numbering.level == 1))


def split_parts(document: ExtractedDocument, tokens: int = PART_TOKENS, breaks: Iterable[str] = ()) -> list[Part]:
    """The whole document in parts. `breaks`: blocks that start a new document in the same file."""
    breaks, parts, current, used = set(breaks), [], [], 0
    heading = under = ""

    def close() -> None:
        nonlocal current, used
        if current:
            parts.append(Part(len(parts) + 1, tuple((b.block_id if b else "", line) for b, line in current), under))
        current, used = [], 0

    for block, line in _lines(document, readable_blocks(document), tokens):
        size = estimated_tokens(line)
        if current and (used + size > tokens or (block and block.block_id in breaks) or (used > MIN_FILL * tokens and _new_section(block))):
            close()
        if not current:
            under = "" if _new_section(block) else heading
        if block is not None and block.content_type == "heading":
            heading = block.clean_text[:100]
        current.append((block, line))
        used += size
    close()
    return parts


def halves(part: Part) -> list[Part]:
    """For a part whose answer was too long to finish."""
    middle = len(part.lines) // 2
    return [Part(part.number, part.lines[:middle], part.under), Part(part.number, part.lines[middle:], part.under)] if middle else [part]


def choose_parts(parts: Sequence[Part], most: int, words: Iterable[str] = ()) -> list[Part]:
    """All of them, or if there are too many: the beginning, the end, and those with most of what
    is looked for (`words`, dates, amounts). In reading order. The caller reports the rest."""
    if len(parts) <= most:
        return list(parts)
    if most < 2:
        return list(parts[:most])
    stems = {w[:5].lower() for w in words if len(w) > 3}

    def worth(part: Part) -> float:
        spoken = {w[:5] for w in re.findall(r"[a-z]{4,}", part.text.lower())}
        return len(stems & spoken) + 0.25 * min(len(find_entities(part.text)), 20)

    middle = sorted(parts[1:-1], key=worth, reverse=True)[:most - 2]
    return sorted([parts[0], parts[-1], *middle], key=lambda p: p.number)


def classification_sample(document: ExtractedDocument, tokens: int = SAMPLE_TOKENS) -> str:
    """The beginning, the headings, and the end: where a document says what it is. All of it, if it is short."""
    lines = [(b, l) for b, l in _lines(document, readable_blocks(document), tokens // 2)]
    if sum(estimated_tokens(l) for _, l in lines) <= tokens:
        return "\n".join(l for _, l in lines)

    def take(items: Iterable[tuple[ExtractedBlock | None, str]], room: float) -> list[str]:
        out = []
        for _, line in items:
            room -= estimated_tokens(line)
            if room < 0:
                break
            out.append(line)
        return out

    start = take(lines, 0.55 * tokens)
    end = take(reversed(lines[len(start):]), 0.2 * tokens)[::-1]
    between = lines[len(start):len(lines) - len(end)]
    headings = take([(b, l) for b, l in between if b is not None and (b.content_type == "heading" or b.section_marker) and len(l) < 200], 0.25 * tokens)
    return "\n".join([*start, "(Not shown here: the text between. Its headings are:)", *headings, "(End of the document:)", *end])
