from pathlib import Path

import pymupdf
import pytest

from rag.chunking import chunk_documents
from rag.loaders import LoaderError, clean_text, load_directory, load_document, table_to_text

# --------------------------------------------------------------------------- fixtures


def make_pdf(path: Path, pages: list[str], password: str | None = None) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    kwargs = {}
    if password:
        kwargs = {
            "encryption": pymupdf.PDF_ENCRYPT_AES_256,
            "user_pw": password,
            "owner_pw": password,
        }
    doc.save(path, **kwargs)
    doc.close()
    return path


# --------------------------------------------------------------------------- clean_text


def test_clean_text_preserves_paragraphs_and_collapses_noise():
    raw = "Title\r\n\r\n\r\n\r\nPara  one\t line.  \nstill one.\n\n\nPara two.\x00"
    assert clean_text(raw) == "Title\n\nPara one line.\nstill one.\n\nPara two."


def test_clean_text_dehyphenates_only_when_asked():
    assert clean_text("experi-\nment", dehyphenate=True) == "experiment"
    assert clean_text("experi-\nment") == "experi-\nment"


# --------------------------------------------------------------------------- PDF


def test_pdf_one_document_per_page_with_1_indexed_pages(tmp_path):
    pdf = make_pdf(tmp_path / "report.pdf", ["Alpha page content.", "Beta page content."])
    docs = load_document(pdf)

    assert [d.page for d in docs] == [1, 2]
    assert "Alpha" in docs[0].text and "Beta" in docs[1].text
    assert all(d.file_type == "pdf" and d.source == "report.pdf" for d in docs)
    assert docs[0].doc_hash == docs[1].doc_hash
    assert docs[0].metadata()["total_pages"] == 2


def test_pdf_blank_pages_skipped_but_numbering_kept(tmp_path):
    pdf = make_pdf(tmp_path / "gaps.pdf", ["First page text here.", "", "Third page text here."])
    assert [d.page for d in load_document(pdf)] == [1, 3]


def test_pdf_without_text_is_rejected_as_scanned(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", ["", ""])
    with pytest.raises(LoaderError, match="scanned"):
        load_document(pdf)


def test_encrypted_pdf_rejected(tmp_path):
    pdf = make_pdf(tmp_path / "secret.pdf", ["Confidential text."], password="pw")
    with pytest.raises(LoaderError, match="password"):
        load_document(pdf)


def test_corrupt_pdf_rejected(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(LoaderError):
        load_document(bad)


# --------------------------------------------------------------------------- PDF tables


def make_table_pdf(path: Path) -> Path:
    """Heading, a ruled 3x3 grid table, then a paragraph below it."""
    cells = [
        ["Service", "Silver Plan", "Gold Plan"],
        ["Specialist", "$70 copay", "$40 copay"],
        ["Urgent care", "$75 copay", "$50 copay"],
    ]
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Benefit Summary", fontsize=12)
    draw_table(page, 80, cells)
    page.insert_text((50, 200), "Copays apply after the visit.", fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_table_to_text_names_each_cell_with_its_column():
    text = table_to_text(
        ["Service", "Silver\nPlan", None, "Col3"],
        [
            ["Tier 4: Speci-\nalty", "30% up to\n$350", "", "x"],
            [None, None, None, None],  # empty row dropped
        ],
    )
    # wrapped cells joined + dehyphenated; empty cells skipped; placeholder header -> bare value
    assert text == "Service: Tier 4: Specialty | Silver Plan: 30% up to $350 | x"


def test_pdf_table_rows_become_self_describing_lines_in_reading_order(tmp_path):
    (doc,) = load_document(make_table_pdf(tmp_path / "plans.pdf"))
    lines = doc.text.splitlines()

    assert "Service: Specialist | Silver Plan: $70 copay | Gold Plan: $40 copay" in lines
    assert "Service: Urgent care | Silver Plan: $75 copay | Gold Plan: $50 copay" in lines
    # heading before the table, paragraph after it; header row not emitted as data
    assert doc.text.index("Benefit Summary") < doc.text.index("Specialist")
    assert doc.text.index("Urgent care") < doc.text.index("Copays apply")
    assert not any(line.startswith("Service: Service") for line in lines)
    assert doc.text.count("$70 copay") == 1  # table text not duplicated by the block pass


def draw_table(page: pymupdf.Page, y0: float, cells: list[list[str]]) -> None:
    x0, w, h = 50, 160, 24
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            rect = pymupdf.Rect(x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y0 + 16), text, fontsize=10)


def test_pdf_caption_carried_to_table_continuing_on_next_page(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Long body paragraph about plans.", fontsize=11)
    page.insert_text((50, 780), "Example C: Three day hospital stay.", fontsize=11)
    page = doc.new_page()  # table starts at the top of the next page
    draw_table(page, 60, [["Plan", "Member pays"], ["Gold", "$6,000"], ["Silver", "$8,000"]])
    page = doc.new_page()  # a page starting with prose gets nothing carried
    page.insert_text((50, 60), "Unrelated closing text.", fontsize=11)
    doc.save(tmp_path / "costs.pdf")
    doc.close()

    docs = load_document(tmp_path / "costs.pdf")

    assert docs[1].text.startswith("Example C: Three day hospital stay.\n\nPlan: Gold")
    assert "Example C" not in docs[2].text
    chunk = next(c for c in chunk_documents(docs) if "$6,000" in c.text)
    assert "Three day hospital stay" in chunk.text


# --------------------------------------------------------------------------- PDF headings


def make_sectioned_pdf(path: Path) -> Path:
    """4 pages: bold headings at two sizes, a section spilling onto the next page, footers."""
    doc = pymupdf.open()
    pages = [
        [
            ("h", 18, "Plans Guide"),
            ("h", 14, "1. Gold Plan"),
            ("b", 10, "Gold covers acupuncture."),
        ],
        [("b", 10, "Gold specialist copay is $40.")],  # continues 1. Gold Plan
        [("h", 14, "2. Silver Plan"), ("b", 10, "Silver specialist copay is $70.")],
        [("b", 10, "Silver has no acupuncture.")],
    ]
    for n, items in enumerate(pages, start=1):
        page = doc.new_page()
        y = 80
        for kind, size, text in items:
            page.insert_text(
                (50, y), text, fontsize=size, fontname="hebo" if kind == "h" else "helv"
            )
            y += 40
        page.insert_text((50, 820), f"Acme Health | Plans Guide | Page {n}", fontsize=8)
    doc.save(path)
    doc.close()
    return path


def test_pdf_headings_become_markdown_and_carry_across_pages(tmp_path):
    docs = load_document(make_sectioned_pdf(tmp_path / "guide.pdf"))

    assert docs[0].text.splitlines()[:3] == ["# Plans Guide", "", "## 1. Gold Plan"]
    assert docs[0].open_headings == ()
    # page 2 has no heading of its own: it inherits the section it continues
    assert docs[1].open_headings == ((1, "Plans Guide"), (2, "1. Gold Plan"))
    # a same-level heading replaces the previous one; the outer title stays
    assert docs[3].open_headings == ((1, "Plans Guide"), (2, "2. Silver Plan"))


def test_pdf_chunks_get_heading_path_from_carried_headings(tmp_path):
    chunks = chunk_documents(load_document(make_sectioned_pdf(tmp_path / "guide.pdf")))
    paths = {c.document.page: c.heading_path for c in chunks}

    assert paths[2] == "Plans Guide > 1. Gold Plan"
    assert paths[4] == "Plans Guide > 2. Silver Plan"
    assert not any(c.text.startswith("#") for c in chunks)  # headings live in the path


def test_pdf_running_footers_removed(tmp_path):
    docs = load_document(make_sectioned_pdf(tmp_path / "guide.pdf"))
    assert not any("Acme Health" in d.text or "Page" in d.text for d in docs)


# --------------------------------------------------------------------------- TXT / MD


def test_text_file_single_document_without_page(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("Line one.\n\nLine two.", encoding="utf-8")
    [doc] = load_document(f)

    assert doc.file_type == "txt" and doc.page is None
    assert doc.text == "Line one.\n\nLine two."
    assert "page" not in doc.metadata()  # Chroma rejects None metadata


def test_markdown_keeps_headings(tmp_path):
    f = tmp_path / "guide.md"
    f.write_text("# Intro\n\nHello.\n\n## Setup\n\nRun it.", encoding="utf-8")
    [doc] = load_document(f)
    assert doc.file_type == "md"
    assert doc.text.startswith("# Intro") and "## Setup" in doc.text


def test_non_utf8_text_falls_back(tmp_path):
    f = tmp_path / "legacy.txt"
    f.write_bytes("café résumé".encode("cp1252"))
    [doc] = load_document(f)
    assert doc.text == "café résumé"


def test_utf8_bom_stripped(tmp_path):
    f = tmp_path / "bom.txt"
    f.write_bytes("﻿Hello".encode())
    assert load_document(f)[0].text == "Hello"


def test_empty_text_file_rejected(tmp_path):
    f = tmp_path / "empty.md"
    f.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(LoaderError, match="empty"):
        load_document(f)


def test_unsupported_extension_rejected(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b", encoding="utf-8")
    with pytest.raises(LoaderError, match="unsupported"):
        load_document(f)


def test_hash_is_stable_and_content_sensitive(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("same", encoding="utf-8")
    b.write_text("same", encoding="utf-8")
    h1 = load_document(a)[0].doc_hash
    assert h1 == load_document(a)[0].doc_hash == load_document(b)[0].doc_hash
    a.write_text("changed", encoding="utf-8")
    assert load_document(a)[0].doc_hash != h1


# --------------------------------------------------------------------------- directory


def test_load_directory_recurses_skips_and_reports(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / ".hidden").mkdir()
    make_pdf(tmp_path / "sub" / "paper.pdf", ["Hi."])  # short but real text must load
    (tmp_path / "readme.md").write_text("# Readme\n\nBody.", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Plain notes.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / ".hidden" / "x.txt").write_text("ignored", encoding="utf-8")

    report = load_directory(tmp_path)

    assert report.loaded_files == ["notes.txt", "readme.md", "sub/paper.pdf"]
    assert {d.source for d in report.documents} == set(report.loaded_files)
    assert set(report.skipped) == {"image.png", "empty.txt"}
    assert "unsupported" in report.skipped["image.png"]


def test_load_directory_missing_dir(tmp_path):
    with pytest.raises(LoaderError):
        load_directory(tmp_path / "nope")
