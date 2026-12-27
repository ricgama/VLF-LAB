"""Tests for scripts/check.py."""

import importlib.util
from pathlib import Path

import nbformat

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("check", ROOT / "scripts" / "check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def _pair(tmp_path, en_body, pt_body, extra=""):
    en = tmp_path / "page.md"
    pt = tmp_path / "page-pt.md"
    en.write_text(f"---\ntype: Reference\n---\n{en_body}", encoding="utf-8")
    pt.write_text(
        f"---\ntype: Reference\nx-translation-of: page\n{extra}---\n{pt_body}", encoding="utf-8"
    )
    return en, pt


def test_outdated_translation_is_reported(tmp_path):
    en, pt = _pair(tmp_path, "# Title\n\nText.\n", "# Título\n\nTexto.\n")
    check.stamp(pt)
    report = check.Report()
    check.check_translation(en, pt, report)
    assert not report.errors

    en.write_text(en.read_text(encoding="utf-8") + "\nNew sentence.\n", encoding="utf-8")
    check.check_translation(en, pt, report)
    assert any("outdated" in error for error in report.errors)


def test_different_structure_is_reported(tmp_path):
    en, pt = _pair(tmp_path, "# A\n\n## B\n", "# A\n")
    report = check.Report()
    check.check_translation(en, pt, report)
    assert any("heading structure" in error for error in report.errors)


def test_footnote_without_source_is_reported(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("---\ntype: Reference\n---\nClaim.[^nowhere]\n", encoding="utf-8")
    report = check.Report()
    check.check_page(page, tmp_path, report)
    assert any("no matching sources" in error for error in report.errors)


def test_unrelated_doi_title_has_low_overlap():
    assert check.title_overlap("Digital Filtering of Signals", "Biomorphic Electronics") < 0.5


def test_palettes_are_unchanged():
    report = check.Report()
    check.check_palettes(report)
    assert not report.errors


def test_image_urls_are_found_in_markdown_and_notebook_json():
    text = (
        "![A map](https://example.org/map.png) and [a page](https://example.org/page)\n"
        '"<img src=\\"https://example.org/photo.jpg\\" alt=\\"Masts\\"/>"'
    )
    found = {url for pair in check.IMAGE_URL_RE.findall(text) for url in pair if url}
    assert found == {"https://example.org/map.png", "https://example.org/photo.jpg"}


def test_error_inside_a_slider_is_reported(tmp_path):
    code = "from ipywidgets import interactive\ninteractive(lambda x=1: 1 / 0, x=(0, 3))"
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)])
    report = check.Report()
    file = tmp_path / "slider.ipynb"
    nbformat.write(notebook, file)
    check.execute_notebooks([file], report)
    assert any("ZeroDivisionError" in error for error in report.errors)


def test_trim_url_removes_the_punctuation_of_the_sentence():
    assert check.trim_url("http://a.org/b.html).") == "http://a.org/b.html"
    assert check.trim_url("https://a.org/c.jpg).*") == "https://a.org/c.jpg"
    assert check.trim_url("https://a.org/x_(y)") == "https://a.org/x_(y)"
