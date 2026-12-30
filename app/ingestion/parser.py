"""Turn an uploaded file into sections of plain text."""

import io
import re
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.models import Section

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
FENCE = re.compile(r"^\s*(```|~~~)")


class UnsupportedFileError(ValueError):
    """The file type is not one we can read."""


class UnreadableFileError(ValueError):
    """The type is supported, but no text could be extracted."""


def parse(filename: str, data: bytes) -> list[Section]:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        sections = _parse_pdf(data)
    elif suffix == ".md":
        sections = _parse_markdown(_decode(data))
    elif suffix == ".txt":
        sections = [Section(text=_decode(data).strip())]
    else:
        raise UnsupportedFileError(f"Unsupported file type '{suffix}'. Use .md, .txt or .pdf.")

    sections = [s for s in sections if s.text]
    if not sections:
        raise UnreadableFileError("No readable text found. Scanned PDFs need OCR first.")
    return sections


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise UnreadableFileError("Text files must be UTF-8 encoded.") from exc


def _parse_markdown(text: str) -> list[Section]:
    """Split on headings, remembering the full path, e.g. 'Handbook > Leave > Parental'."""
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []
    in_code = False

    def flush() -> None:
        heading = " > ".join(title for _, title in path)
        sections.append(Section(text="\n".join(lines).strip(), heading=heading))
        lines.clear()

    for line in text.split("\n"):
        if FENCE.match(line):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)  # '# note' in code is not a heading
        if match:
            flush()
            level = len(match[1])
            path = [(lv, title) for lv, title in path if lv < level] + [(level, match[2])]
        else:
            lines.append(line)
    flush()
    return sections


def _parse_pdf(data: bytes) -> list[Section]:
    try:
        pages = PdfReader(io.BytesIO(data)).pages
        return [
            Section(text=(page.extract_text() or "").strip(), page=number)
            for number, page in enumerate(pages, start=1)
        ]
    except (PyPdfError, ValueError, KeyError) as exc:
        raise UnreadableFileError("The PDF is damaged or password protected.") from exc
