"""Reading text from a picture of a page, with Tesseract if it is installed.

Tesseract is a separate free program, not a Python package. Without it scanned pages are
reported as not read, and everything else works. Its own score for every word is kept: it
is the only confidence value in an extraction.

Any other OCR program can take its place: a function that turns a PNG into lines.
"""

import shutil
import subprocess
from collections.abc import Callable

from src.ingestion.layout import Line

DPI = 300  # what Tesseract is made for; 150 loses small print
TIMEOUT_SECONDS = 120  # for one page

_Word = tuple[str, float, list[float]]  # text, score, position
Ocr = Callable[[bytes], list[Line]]  # PNG of a page -> lines, positions in pixels


class OcrFailed(RuntimeError):
    pass


def find_tesseract(languages: str = "eng") -> Ocr | None:
    """An OCR function, or None if Tesseract is not installed or lacks a language ("eng+hin")."""
    program = shutil.which("tesseract")
    if program is None:
        return None
    listed = subprocess.run([program, "--list-langs"], capture_output=True, text=True, timeout=30).stdout.split()
    if not set(languages.split("+")) <= set(listed):
        return None

    def read(png: bytes) -> list[Line]:
        try:
            done = subprocess.run([program, "stdin", "stdout", "-l", languages, "--dpi", str(DPI), "tsv"],
                                  input=png, capture_output=True, timeout=TIMEOUT_SECONDS)
        except (subprocess.TimeoutExpired, OSError) as error:
            raise OcrFailed(f"Tesseract stopped: {type(error).__name__}") from error
        if done.returncode:
            raise OcrFailed(f"Tesseract stopped with code {done.returncode}")
        return parse_tsv(done.stdout.decode("utf-8", "replace"))

    return read


def _split_at_gaps(words: list[_Word]) -> list[list[_Word]]:
    """Tesseract joins the cells of a table row into one line. A gap much wider than a space keeps them apart."""
    out = [words[:1]]
    for before, word in zip(words, words[1:]):
        if word[2][0] - before[2][2] > 2 * (before[2][3] - before[2][1]):
            out.append([])
        out[-1].append(word)
    return out


def parse_tsv(tsv: str) -> list[Line]:
    """Tesseract's table has one row per word. Words of the same line are joined."""
    lines: dict[tuple[str, ...], list[_Word]] = {}
    for row in tsv.split("\n")[1:]:
        cells = row.rstrip("\r").split("\t")
        if len(cells) == 12 and cells[0] == "5" and cells[11].strip():
            x, y, w, h = map(float, cells[6:10])
            lines.setdefault(tuple(cells[1:5]), []).append((cells[11], max(0.0, float(cells[10])) / 100, [x, y, x + w, y + h]))
    out = []
    for words in (part for line in lines.values() for part in _split_at_gaps(line)):
        boxes = [b for *_, b in words]
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        out.append(Line(" ".join(w for w, *_ in words), box, box[3] - box[1], confidence=sum(c for _, c, _ in words) / len(words)))
    return out
