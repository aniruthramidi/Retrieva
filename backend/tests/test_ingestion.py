import pytest
from docx import Document
from reportlab.pdfgen import canvas

from app.chunking import Section, chunk_section, normalize_text
from app.errors import (
    CorruptedDocumentError,
    DocumentDecodingError,
    EmptyDocumentError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
)
from app.loaders import load_document


def test_normalize_text_cleans_whitespace_and_keeps_paragraphs():
    raw = "a  b\t c\r\n\r\n\r\n\r\nnext\x00 line  "
    assert normalize_text(raw) == "a b c\n\nnext line"


def test_normalize_text_drops_byte_order_marks():
    assert normalize_text("\ufeffRemote work policy") == "Remote work policy"


def test_bom_and_plain_text_files_get_the_same_document_id(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("Remote work policy", encoding="utf-8")
    with_bom = tmp_path / "bom.txt"
    with_bom.write_bytes(b"\xef\xbb\xbfRemote work policy")
    assert load_document(with_bom).document_id == load_document(plain).document_id
    assert load_document(with_bom).sections[0].text == "Remote work policy"


def test_chunking_uses_overlapping_windows():
    section = Section(index=0, text=" ".join(f"w{i}" for i in range(25)))
    chunks = chunk_section(
        section, document_id="d" * 64, chunk_size=10, chunk_overlap=2
    )
    assert [c.text.split()[0] for c in chunks] == ["w0", "w8", "w16"]
    assert chunks[1].text.split()[:2] == ["w8", "w9"]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert len({c.chunk_id for c in chunks}) == 3


def test_chunk_ids_are_deterministic_and_metadata_is_kept():
    section = Section(index=1, text="hello world", page_number=3, heading="Intro")
    first = chunk_section(section, document_id="d" * 64)
    second = chunk_section(section, document_id="d" * 64)
    assert first == second
    assert first[0].page_number == 3 and first[0].heading == "Intro"


@pytest.mark.parametrize(
    "size,overlap", [(0, 0), (5, 5), (5, -1), (True, 0), (2.5, 0), (5, 1.5)]
)
def test_chunking_rejects_bad_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_section(
            Section(index=0, text="a b c"),
            document_id="d" * 64,
            chunk_size=size,
            chunk_overlap=overlap,
        )


def test_chunking_rejects_negative_starting_index():
    with pytest.raises(ValueError, match="starting_chunk_index"):
        chunk_section(
            Section(index=0, text="a b c"),
            document_id="d" * 64,
            starting_chunk_index=-1,
        )


def test_text_and_markdown_load(tmp_path):
    for name in ("note.txt", "note.md"):
        path = tmp_path / name
        path.write_text("Remote work  is allowed.\n\nTwo days.", encoding="utf-8")
        document = load_document(path)
        assert document.file_name == name
        assert len(document.document_id) == 64
        assert document.sections[0].text == "Remote work is allowed.\n\nTwo days."
        assert document.chunks()


def test_same_content_gives_same_document_id(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("same words here", encoding="utf-8")
    b.write_text("same words here", encoding="utf-8")
    assert load_document(a).document_id == load_document(b).document_id


def test_non_utf8_and_empty_text_are_rejected(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(DocumentDecodingError):
        load_document(bad)

    empty = tmp_path / "empty.txt"
    empty.write_text("  \n\n ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(empty)


def test_unsupported_extension_is_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(path)


def test_pdf_pages_become_sections_with_page_numbers(tmp_path):
    path = tmp_path / "doc.pdf"
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, "First page about onboarding.")
    pdf.showPage()
    pdf.drawString(72, 720, "Second page about security.")
    pdf.save()

    document = load_document(path)
    assert [s.page_number for s in document.sections] == [1, 2]
    assert "security" in document.sections[1].text


def test_pdf_without_text_and_corrupt_pdf_are_rejected(tmp_path):
    blank = tmp_path / "blank.pdf"
    pdf = canvas.Canvas(str(blank))
    pdf.showPage()
    pdf.save()
    with pytest.raises(NoExtractableTextError):
        load_document(blank)

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a pdf")
    with pytest.raises(CorruptedDocumentError):
        load_document(corrupt)


def test_docx_sections_follow_headings(tmp_path):
    path = tmp_path / "doc.docx"
    document = Document()
    document.add_heading("Leave", level=1)
    document.add_paragraph("Employees get 25 days.")
    document.add_heading("Remote", level=1)
    document.add_paragraph("Two days from home.")
    document.save(path)

    loaded = load_document(path)
    assert [s.heading for s in loaded.sections] == ["Leave", "Remote"]
    assert loaded.chunks()[1].heading == "Remote"


def test_corrupt_docx_is_rejected(tmp_path):
    path = tmp_path / "bad.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(CorruptedDocumentError):
        load_document(path)


def test_docx_tables_are_extracted_in_document_order(tmp_path):
    path = tmp_path / "rates.docx"
    document = Document()
    document.add_heading("Support", level=1)
    document.add_paragraph("Response targets by priority:")
    table = document.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Priority"
    table.rows[0].cells[1].text = "Target"
    table.rows[1].cells[0].text = "P1 critical"
    table.rows[1].cells[1].text = "15 minutes"
    document.add_paragraph("Escalate to the duty manager after that.")
    document.save(path)

    loaded = load_document(path)
    assert [s.heading for s in loaded.sections] == ["Support"]
    text = loaded.sections[0].text
    assert "P1 critical | 15 minutes" in text
    assert text.index("Response targets") < text.index("P1 critical")
    assert text.index("P1 critical") < text.index("Escalate")


def test_docx_with_only_a_table_still_loads(tmp_path):
    path = tmp_path / "only-table.docx"
    document = Document()
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Leave"
    table.rows[0].cells[1].text = "25 days"
    document.save(path)
    assert "Leave | 25 days" in load_document(path).sections[0].text
