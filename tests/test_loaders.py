from pathlib import Path

import pymupdf
import pytest

from rag.loaders import LoaderError, clean_text, load_directory, load_document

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
