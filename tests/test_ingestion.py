import io

import pytest
from pypdf import PdfWriter

from app.ingestion.chunker import chunk_sections
from app.ingestion.parser import UnreadableFileError, UnsupportedFileError, parse
from app.models import Section


def words(text: str) -> int:
    return len(text.split())


def chunk(text: str, limit: int, heading: str = ""):
    return chunk_sections([Section(text=text, heading=heading)], "doc.md", limit, words)


def test_markdown_keeps_the_heading_path():
    md = b"# Handbook\nintro\n## Leave\n### Parental\n16 weeks\n## Pay\nmonthly"
    assert [(s.heading, s.text) for s in parse("a.md", md)] == [
        ("Handbook", "intro"),
        ("Handbook > Leave > Parental", "16 weeks"),
        ("Handbook > Pay", "monthly"),
    ]


def test_hash_inside_a_code_block_is_not_a_heading():
    sections = parse("a.md", b"# Setup\n```bash\n# install\nmake\n```\ndone")
    assert len(sections) == 1
    assert "# install" in sections[0].text


@pytest.mark.parametrize(
    ("name", "data", "error"),
    [
        ("a.exe", b"x", UnsupportedFileError),
        ("noextension", b"x", UnsupportedFileError),
        ("a.txt", b"  \n ", UnreadableFileError),
        ("a.txt", b"\xff\xfe\x00", UnreadableFileError),
        ("a.pdf", b"not a pdf", UnreadableFileError),
    ],
)
def test_bad_files_are_rejected_clearly(name, data, error):
    with pytest.raises(error):
        parse(name, data)


def test_pdf_without_text_is_rejected():
    writer, buffer = PdfWriter(), io.BytesIO()
    writer.add_blank_page(100, 100)
    writer.write(buffer)
    with pytest.raises(UnreadableFileError):
        parse("scan.pdf", buffer.getvalue())


def test_short_paragraphs_share_a_chunk():
    chunks = chunk("One two.\n\nThree four.", 10)
    assert [c.text for c in chunks] == ["One two.\n\nThree four."]


def test_no_chunk_exceeds_the_budget_and_no_word_is_lost():
    sentences = [f"Fact{i} is about item{i} here." for i in range(60)]
    text = "\n\n".join(" ".join(sentences[i : i + 12]) for i in range(0, 60, 12))
    text += "\n\n" + " ".join(f"dump{i}" for i in range(50))  # no punctuation at all
    chunks = chunk(text, 20, heading="A > B")
    assert all(words(c.searchable) <= 20 for c in chunks)
    assert set(text.split()) <= {w for c in chunks for w in c.text.split()}


def test_neighbouring_chunks_overlap_by_one_sentence():
    chunks = chunk(" ".join(f"Fact number {i}." for i in range(12)), 15)
    assert chunks[1].text.startswith(chunks[0].text.split(". ")[-1])


def test_a_word_longer_than_the_budget_is_still_split():
    chunks = chunk_sections([Section(text="x" * 100)], "a.txt", 30, len)
    assert all(len(c.text) <= 30 for c in chunks)
    assert "".join(c.text for c in chunks) == "x" * 100


def test_ids_are_stable_and_change_with_content():
    assert chunk("Same text.", 10)[0].id == chunk("Same text.", 10)[0].id
    assert chunk("Same text.", 10)[0].id != chunk("New text.", 10)[0].id
