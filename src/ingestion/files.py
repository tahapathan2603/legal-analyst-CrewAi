"""Is this a file we can read? Decided by its content, before anything tries to parse it."""

import hashlib
import io
import zipfile
from typing import Literal

from src.schemas.document import FileType

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_UNPACKED_BYTES = 400 * 1024 * 1024  # a .docx is a ZIP file, and a small one can unpack to terabytes
MAX_PAGES = 1500

RejectionCode = Literal[
    "empty_file", "too_large", "unsupported_format", "corrupted", "password_protected", "too_many_pages", "empty_document"]

_OTHER_FORMATS = (
    (b"{\\rtf", "an RTF file"), (b"\x89PNG", "a PNG picture"), (b"\xff\xd8\xff", "a JPEG picture"),
    (b"II*\x00", "a TIFF picture"), (b"MM\x00*", "a TIFF picture"))


class DocumentRejected(ValueError):
    """The file cannot be read at all. `code` is for programs; the message says what to do."""

    def __init__(self, code: RejectionCode, message: str):
        super().__init__(message)
        self.code: RejectionCode = code


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_type(data: bytes, max_bytes: int = MAX_FILE_BYTES) -> FileType:
    """The real type of the file, or DocumentRejected with the reason."""
    if not data:
        raise DocumentRejected("empty_file", "The file is empty (0 bytes). Upload it again.")
    if len(data) > max_bytes:
        raise DocumentRejected("too_large", f"The file has {len(data) / 1e6:.0f} MB; the limit is {max_bytes / 1e6:.0f} MB. "
                                            "Split it, or save it with smaller pictures.")
    if b"%PDF-" in data[:1024]:  # some programs write a few bytes before it
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        return _word_file(data)
    if data.startswith(b"\xd0\xcf\x11\xe0"):  # Microsoft's older container
        if "EncryptedPackage".encode("utf-16-le") in data:
            raise DocumentRejected("password_protected", "The file is protected by a password. Save a copy without one and upload that.")
        raise DocumentRejected("unsupported_format", "This is an older Office file (.doc). Open it in Word and save it as .docx or PDF.")
    what = next((name for magic, name in _OTHER_FORMATS if data.startswith(magic)), "not a PDF or Word file")
    raise DocumentRejected("unsupported_format", f"This is {what}. Only PDF and Word (.docx) files can be read." + (
        " Save the picture as a PDF first." if "picture" in what else ""))


def _word_file(data: bytes) -> FileType:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if sum(i.file_size for i in archive.infolist()) > MAX_UNPACKED_BYTES:
                raise DocumentRejected("too_large", "The file unpacks to more than the limit. It was not opened.")
            if "[Content_Types].xml" not in names:
                raise DocumentRejected("unsupported_format", "This is a ZIP file. Upload the PDF or Word files in it one by one.")
            types = archive.read("[Content_Types].xml")
            if b"wordprocessingml.document.main+xml" in types:
                broken = archive.testzip()
                if broken:
                    raise DocumentRejected("corrupted", "The Word file is damaged. Open it in Word, save it again, and upload that.")
                return "docx"
    except (zipfile.BadZipFile, EOFError, KeyError, NotImplementedError, RuntimeError, OSError) as error:
        raise DocumentRejected("corrupted", "The Word file is damaged or incomplete. Open it in Word, save it again, "
                                            "and upload that.") from error
    if b"macroEnabled" in types or b"template.main" in types:
        raise DocumentRejected("unsupported_format", "This is a Word template or a Word file with macros. Save it as an ordinary .docx.")
    raise DocumentRejected("unsupported_format", "This is an Office file, but not a Word document. Only PDF and .docx can be read.")
