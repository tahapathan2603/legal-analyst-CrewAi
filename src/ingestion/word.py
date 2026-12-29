"""Word files to blocks. python-docx opens the file; the content is read from its XML.

python-docx's own paragraph.text leaves out things that matter in a contract:
  - automatic numbers. Word stores "The Tenant shall pay" and draws the "4.1" itself
    (_Numbers works them out from the document's list settings);
  - text somebody inserted with "track changes" switched on, and what they deleted;
  - footnotes, text boxes, and fields such as a date picker (content controls).
"""

import io
import re
from collections import defaultdict
from collections.abc import Iterator

import docx
from docx.document import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml
from docx.oxml.ns import qn

from src.ingestion.files import DocumentRejected
from src.ingestion.structure import heading_basis
from src.schemas.document import (
    ExtractedBlock,
    ExtractedPage,
    ExtractedTable,
    ExtractionWarning,
    Numbering,
    TrackedChange,
)

_CONTAINERS = {qn(f"w:{t}") for t in ("sdt", "sdtContent", "ins", "moveTo", "customXml", "smartTag", "hyperlink", "fldSimple")}
_TEXTBOX, _DRAWING, _FALLBACK = qn("w:txbxContent"), qn("w:drawing"), "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_OFF = ("0", "false", "off", "none")


def read_word(data: bytes) -> tuple[dict, list[ExtractedPage], list[ExtractedBlock], list[ExtractionWarning]]:
    """(metadata fields, no pages, blocks without ids or order numbers, warnings)"""
    try:
        document = docx.Document(io.BytesIO(data))
        return _Reader(document).read()
    except Exception as error:
        raise DocumentRejected("corrupted", "The Word file is damaged and could not be read. Open it in Word, save it again, "
                                            "and upload that.") from error


class _Reader:
    def __init__(self, document: Document):
        self.document = document
        self.styles = {s.get(qn("w:styleId")): s for s in document.styles.element.findall(qn("w:style"))}
        self.default_style = next((i for i, s in self.styles.items() if s.get(qn("w:type")) == "paragraph" and s.get(qn("w:default")) in ("1", "true")), None)
        self.numbers = _Numbers(self._part(RT.NUMBERING), self._style_values)
        self.notes = {kind: {n.get(qn("w:id")): n for n in root.findall(qn(f"w:{kind}")) if n.get(qn("w:type")) in (None, "normal")}
                      for kind, rel in (("footnote", RT.FOOTNOTES), ("endnote", RT.ENDNOTES)) if (root := self._part(rel)) is not None}
        self.note_numbers: dict[tuple[str, str], int] = {}
        self.warnings: list[ExtractionWarning] = []
        self.blocks: list[ExtractedBlock] = []

    def read(self):
        margins = self._margins()
        self.blocks += margins["header"]
        self._content(self.document.element.body)
        self.blocks += margins["footer"]
        self._warn()
        core = self.document.core_properties
        meta = {"title": core.title or None, "author": core.author or None, "created": core.created, "modified": core.modified}
        return meta, [], self.blocks, self.warnings

    # --- The body, in order ---------------------------------------------------------------------

    def _content(self, parent, basis: str | None = None) -> None:
        for element in parent:
            if element.tag == qn("w:p"):
                self._paragraph(element, basis)
            elif element.tag == qn("w:tbl"):
                self._table(element)
            elif element.tag in _CONTAINERS:
                self._content(element, basis)

    def _paragraph(self, p, basis: str | None = None) -> None:
        text, notes, changes = self._text(p)
        style = self._style_id(p)
        name = self._style_name(style)
        number = self.numbers.next(p, style) if text.strip() else None
        level = self._heading_level(p, style)
        bold = self._bold(p, style)
        kind = "paragraph"
        why = basis
        if level is not None or (name or "").lower() == "title":
            kind, why = "heading", f"style '{name}'"
        elif number and number.label == "•":
            kind = "list_item"
        elif why is None and (why := heading_basis(text, 1 + text.count("\n"), bold=bold)):
            kind = "heading"
        break_before = _is_on(p.find(f"{qn('w:pPr')}/{qn('w:pageBreakBefore')}")) or self._break_waiting
        self._break_waiting = any(b.get(qn("w:type")) == "page" for b in p.iter(qn("w:br")))
        if text.strip() or changes:
            self.blocks.append(self._block(kind, text, numbering=number, heading_level=level, style=name, basis=why,
                                           tracked_changes=changes, page_break_before=break_before))
        else:
            self._break_waiting = self._break_waiting or break_before
        for box in (b for b in p.iter(_TEXTBOX) if not _inside(b, _FALLBACK, p) and not _inside(b, _TEXTBOX, p)):
            self._content(box, "text box")
        for picture in (d for d in p.iter(_DRAWING, qn("w:pict")) if not _inside(d, _FALLBACK, p)):
            if any(e.tag.endswith(("}blip", "}imagedata")) for e in picture.iter()):
                self.blocks.append(self._block("image", ""))
        for kind_, note_id in notes:
            note = self.notes.get(kind_, {}).get(note_id)
            if note is not None:
                texts = [self._text(q)[0].strip() for q in note.iter(qn("w:p"))]
                self.blocks.append(self._block("footnote", "\n".join(t for t in texts if t), basis=kind_, numbering=Numbering(
                    label=str(self.note_numbers[kind_, note_id]), source="automatic")))

    _break_waiting = False

    def _table(self, tbl) -> None:
        rows: list[list[str | None]] = []
        changes: list[TrackedChange] = []
        for tr in _children(tbl, "w:tr"):
            row: list[str | None] = [None] * int(_value(tr.find(f"{qn('w:trPr')}/{qn('w:gridBefore')}")) or 0)
            for tc in _children(tr, "w:tc"):
                props = tc.find(qn("w:tcPr"))
                merge = props.find(qn("w:vMerge")) if props is not None else None
                covered = merge is not None and (_value(merge) or "continue") == "continue"
                row.append(None if covered else self._cell(tc, changes))
                row += [None] * (int(_value(props.find(qn("w:gridSpan")) if props is not None else None) or 1) - 1)
            rows.append(row)
        if any(c for r in rows for c in r):
            text = "\n".join("\t".join(c or "" for c in r) for r in rows)
            self.blocks.append(self._block("table", text, table=ExtractedTable(rows=rows), tracked_changes=changes, page_break_before=self._break_waiting))
            self._break_waiting = False
        if any(True for tr in tbl.iter(qn("w:tbl"))) and len(list(tbl.iter(qn("w:tbl")))) > 1:
            self._note("nested_table", "A table has another table inside a cell. The inner one was read as lines of text in that cell.")

    def _cell(self, tc, changes: list[TrackedChange]) -> str:
        out = []
        for element in _walk(tc):
            if element.tag == qn("w:tbl"):
                out += ["\t".join(self._cell(c, changes) for c in _children(tr, "w:tc")) for tr in _children(element, "w:tr")]
            else:
                text, _, changed = self._text(element)
                changes += changed
                number = self.numbers.next(element, self._style_id(element)) if text.strip() else None
                out.append(f"{number.label} {text}" if number else text)
        return "\n".join(t for t in out if t.strip()).strip()

    # --- One paragraph ----------------------------------------------------------------------------

    def _text(self, p) -> tuple[str, list[tuple[str, str]], list[TrackedChange]]:
        """The text as it reads with every tracked change accepted; the notes it refers to; the changes."""
        out: list[str] = []
        notes: list[tuple[str, str]] = []
        changes: list[TrackedChange] = []

        def visit(element, author: str | None = None, inserted: bool = False) -> None:
            for e in element:
                tag = e.tag
                if tag in (_TEXTBOX, _FALLBACK, qn("w:pPr"), qn("w:rPr"), qn("w:tbl"), qn("w:instrText")):
                    continue
                if tag in (qn("w:del"), qn("w:moveFrom")):
                    gone = "".join(t.text or "" for t in e.iter(qn("w:delText"), qn("w:t")))
                    if gone:
                        changes.append(TrackedChange(kind="deleted", text=gone, author=e.get(qn("w:author"))))
                elif tag in (qn("w:ins"), qn("w:moveTo")):
                    start = len(out)
                    visit(e)
                    if added := "".join(out[start:]):
                        changes.append(TrackedChange(kind="inserted", text=added, author=e.get(qn("w:author"))))
                elif tag == qn("w:t"):
                    out.append(e.text or "")
                elif tag == qn("w:tab") or tag == qn("w:ptab"):
                    out.append("\t")
                elif tag == qn("w:cr") or (tag == qn("w:br") and e.get(qn("w:type")) in (None, "textWrapping")):
                    out.append("\n")
                elif tag == qn("w:noBreakHyphen"):
                    out.append("-")
                elif tag == qn("w:sym"):
                    code = int(e.get(qn("w:char")) or "FFFD", 16)
                    out.append(chr(code))
                elif tag in (qn("w:footnoteReference"), qn("w:endnoteReference")):
                    kind, note_id = "footnote" if tag == qn("w:footnoteReference") else "endnote", e.get(qn("w:id"))
                    count = sum(k == kind for k, _ in self.note_numbers)
                    out.append(f"^{self.note_numbers.setdefault((kind, note_id), count + 1)}")
                    notes.append((kind, note_id))
                else:
                    visit(e)

        visit(p)
        return "".join(out), notes, changes

    def _style_id(self, p) -> str | None:
        return _value(p.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")) or self.default_style

    def _style_name(self, style: str | None) -> str | None:
        element = self.styles.get(style)
        return _value(element.find(qn("w:name"))) if element is not None else style

    def _style_values(self, style: str | None, path: str) -> Iterator[tuple[str, object]]:
        """(style id, element) for the style and those it is based on, nearest first."""
        seen = set()
        while style in self.styles and style not in seen:
            seen.add(style)
            element = self.styles[style]
            if (found := element.find("/".join(qn(t) for t in path.split("/")))) is not None:
                yield style, found
            style = _value(element.find(qn("w:basedOn")))

    def _heading_level(self, p, style: str | None) -> int | None:
        name = (self._style_name(style) or "").lower()
        if m := re.match(r"heading (\d)$", name):
            return int(m.group(1))
        own = p.find(f"{qn('w:pPr')}/{qn('w:outlineLvl')}")
        found = own if own is not None else next((e for _, e in self._style_values(style, "w:pPr/w:outlineLvl")), None)
        value = int(_value(found) or 9) if found is not None else 9
        return value + 1 if value < 9 else None

    def _bold(self, p, style: str | None) -> bool:
        by_style = next((_is_on(e) for _, e in self._style_values(style, "w:rPr/w:b")), False)
        runs = [r for r in p.iter(qn("w:r")) if any(re.search(r"\w", t.text or "") for t in r.iter(qn("w:t")))]
        own = [r.find(f"{qn('w:rPr')}/{qn('w:b')}") for r in runs]
        return bool(runs) and all(by_style if b is None else _is_on(b) for b in own)

    # --- The rest of the file ----------------------------------------------------------------------

    def _margins(self) -> dict[str, list[ExtractedBlock]]:
        out: dict[str, list[ExtractedBlock]] = {"header": [], "footer": []}
        seen = set()
        for section in self.document.sections:
            for kind in out:
                for which in ("", "first_page_", "even_page_"):
                    if (which == "first_page_" and not section.different_first_page_header_footer) or (
                            which == "even_page_" and not self.document.settings.odd_and_even_pages_header_footer):
                        continue
                    part = getattr(section, f"{which}{kind}")
                    if part.is_linked_to_previous:
                        continue
                    lines = [self._cell(e, []) if e.tag == qn("w:tbl") else self._text(e)[0] for e in _walk(part._element)]
                    text = "\n".join(l for l in lines if l.strip())
                    if text and (kind, text) not in seen:
                        seen.add((kind, text))
                        out[kind].append(self._block(kind, text, basis=(which.replace("_", " ") + kind).strip()))
        return out

    def _warn(self) -> None:
        self._note("no_pages", "A Word file has no fixed pages, so blocks have no page numbers. Convert it to PDF if page references are needed.", "notice")
        changed = [b for b in self.blocks if b.tracked_changes]
        if changed:
            count = sum(len(b.tracked_changes) for b in changed)
            self._note("tracked_changes", f"The file has {count} tracked change(s) that nobody has accepted or rejected. The text was read as if all were "
                                          "accepted; each change is kept with its block. Find out which version was agreed.")
        if (comments := self._part(RT.COMMENTS)) is not None and (n := len(comments.findall(qn("w:comment")))):
            self._note("comments", f"The file has {n} comment(s) in the margin. They are not part of the text and were not read.", "notice")
        pictures = sum(b.content_type == "image" for b in self.blocks)
        if pictures:
            words = sum(len(b.text) for b in self.blocks)
            self._note("picture_not_read", f"The file has {pictures} picture(s). Any words in them were not read." + (
                " There is little other text, so these may be scanned pages. Save the file as a PDF to read them by OCR." if words < 300 else ""),
                "warning" if words < 300 else "notice")
        if self.numbers.unknown:
            self._note("number_format_unknown", f"Some automatic numbers use a format that could not be worked out ({', '.join(sorted(self.numbers.unknown))}). "
                                                "Those paragraphs have no number here.")

    def _note(self, code: str, message: str, level: str = "warning") -> None:
        if not any(w.code == code for w in self.warnings):
            self.warnings.append(ExtractionWarning(code=code, message=message, level=level))

    def _part(self, relation: str):
        """The root element of a part such as the footnotes, or None."""
        for rel in self.document.part.rels.values():
            if rel.reltype == relation and not rel.is_external:
                part = rel.target_part
                return part.element if hasattr(part, "element") else parse_xml(part.blob)
        return None

    def _block(self, kind: str, text: str, **more) -> ExtractedBlock:
        return ExtractedBlock(block_id="", sequence=0, content_type=kind, text=text, method="docx", **more)


class _Numbers:
    """Word's automatic numbers. A paragraph names a list and a level; the list says how each level
    counts and looks ("%1.%2" is 4.1). Counting has to follow the document from the start."""

    def __init__(self, root, style_values):
        self.style_values = style_values
        self.levels: dict[str, dict[int, dict]] = {}  # abstract list -> level -> settings
        self.lists: dict[str, tuple[str, dict[int, int]]] = {}  # list -> (abstract list, restarts)
        self.counts: dict[str, dict[int, int]] = defaultdict(dict)
        self.restarted: set[tuple[str, int]] = set()
        self.unknown: set[str] = set()
        if root is None:
            return
        linked, links = {}, {}
        for abstract in root.findall(qn("w:abstractNum")):
            key = abstract.get(qn("w:abstractNumId"))
            self.levels[key] = {int(l.get(qn("w:ilvl"))): self._level(l) for l in abstract.findall(qn("w:lvl"))}
            if (s := _value(abstract.find(qn("w:styleLink")))):
                linked[s] = key
            if (s := _value(abstract.find(qn("w:numStyleLink")))):
                links[key] = s
        for key, style in links.items():  # a list that borrows its look from a list style
            self.levels[key] = self.levels.get(linked.get(style, ""), {})
        for num in root.findall(qn("w:num")):
            restarts = {}
            for change in num.findall(qn("w:lvlOverride")):
                start = _value(change.find(qn("w:startOverride")))
                if start is not None:
                    restarts[int(change.get(qn("w:ilvl")))] = int(start)
            self.lists[num.get(qn("w:numId"))] = (_value(num.find(qn("w:abstractNumId"))), restarts)

    @staticmethod
    def _level(lvl) -> dict:
        return {"start": int(_value(lvl.find(qn("w:start"))) or 1), "format": _value(lvl.find(qn("w:numFmt"))) or "decimal",
                "text": _value(lvl.find(qn("w:lvlText"))) or "", "style": _value(lvl.find(qn("w:pStyle"))),
                "legal": _is_on(lvl.find(qn("w:isLgl")))}

    def next(self, p, style: str | None) -> Numbering | None:
        """The number Word shows before this paragraph. Must be asked once per paragraph, in order."""
        own = p.find(f"{qn('w:pPr')}/{qn('w:numPr')}")
        list_id = _value(own.find(qn("w:numId"))) if own is not None else None
        depth = _value(own.find(qn("w:ilvl"))) if own is not None else None
        if list_id is None:
            for from_style, found in self.style_values(style, "w:pPr/w:numPr"):
                if (list_id := _value(found.find(qn("w:numId")))) is not None:
                    levels = self.levels.get(self.lists.get(list_id, ("", {}))[0], {})
                    depth = depth or next((str(n) for n, l in levels.items() if l["style"] == from_style), None) or _value(found.find(qn("w:ilvl")))
                    break
        if list_id in (None, "0") or list_id not in self.lists:
            return None
        abstract, restarts = self.lists[list_id]
        level, levels, counts = int(depth or 0), self.levels.get(abstract, {}), self.counts[abstract]
        if level not in levels:
            return None
        if level in restarts and (list_id, level) not in self.restarted:
            self.restarted.add((list_id, level))
            counts[level] = restarts[level]
        else:
            counts[level] = counts[level] + 1 if level in counts else levels[level]["start"]
        for deeper in [n for n in counts if n > level]:
            del counts[deeper]
        for n in range(level):
            if n in levels:
                counts.setdefault(n, levels[n]["start"])
        look = levels[level]
        if look["format"] == "bullet":
            return Numbering(label="•", source="automatic")
        if look["format"] == "none" and "%" not in look["text"]:
            return None
        try:
            label = re.sub(r"%(\d)", lambda m: _figure(counts[int(m.group(1)) - 1], "decimal" if look["legal"] else levels[int(m.group(1)) - 1]["format"]), look["text"])
        except (KeyError, ValueError) as problem:
            self.unknown.add(str(problem).strip("'"))
            return None
        label = label.strip()
        return Numbering(label=label.rstrip(".") if re.search(r"\w\.$", label) else label, source="automatic") if label else None


def _figure(n: int, style: str) -> str:
    if style == "decimal":
        return str(n)
    if style == "decimalZero":
        return f"{n:02d}"
    if style in ("lowerLetter", "upperLetter"):  # after z: aa, bb
        letter = chr(97 + (n - 1) % 26) * ((n - 1) // 26 + 1)
        return letter if style == "lowerLetter" else letter.upper()
    if style in ("lowerRoman", "upperRoman"):
        out = ""
        for value, digits in ((100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
            while n >= value:
                out, n = out + digits, n - value
        return out if style == "lowerRoman" else out.upper()
    if style == "none":
        return ""
    raise ValueError(style)


def _value(element) -> str | None:
    return element.get(qn("w:val")) if element is not None else None


def _is_on(element) -> bool:
    return element is not None and (_value(element) or "1").lower() not in _OFF


def _inside(element, tag: str, stop) -> bool:
    parent = element.getparent()
    while parent is not None and parent is not stop:
        if parent.tag == tag:
            return True
        parent = parent.getparent()
    return False


def _walk(parent) -> Iterator:
    """Paragraphs and tables in order, also those inside a content control."""
    for e in parent:
        if e.tag in (qn("w:p"), qn("w:tbl")):
            yield e
        elif e.tag in _CONTAINERS:
            yield from _walk(e)


def _children(parent, name: str) -> Iterator:
    for e in parent:
        if e.tag == qn(name):
            yield e
        elif e.tag in _CONTAINERS:
            yield from _children(e, name)
