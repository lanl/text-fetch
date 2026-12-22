"""Exercise the installed corpus import path with real text and raster PDFs."""

import shutil
import tarfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from click.testing import CliRunner

from text_fetch import corpus_pdf
from text_fetch.cli import cli
from text_fetch.corpus_ocr import is_rasterizer_available, is_vision_available
from text_fetch.corpus_pdf import summary_for_pdf
from text_fetch.pmc import JATSValidator, ValidationStatus

PDFS = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture(autouse=True)
def _isolate_docling_auto_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure local Granite-Docling HF caches never hijack fast+OCR PDF tests."""
    from text_fetch import corpus_docling

    monkeypatch.setattr(
        corpus_docling, "resolve_cached_docling_for_auto", lambda **_: None
    )


def test_pdf_title_abstract_and_two_column_reading_order(tmp_path: Path) -> None:
    output = tmp_path / "study.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(PDFS / "two-column.pdf"), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert JATSValidator().validate_file(output).status == ValidationStatus.VALID
    root = ET.parse(output)
    assert root.findtext(".//article-title") == "Cedar grove – gauge study"
    assert root.findtext(".//abstract/p") == (
        "Rain measurements were compared at two fixed stations. "
        "Both instruments were checked before each observation."
    )
    assert root.find(".//abstract[@abstract-type='excerpt']") is None
    pages = root.findall("./body/sec[@sec-type='page']")
    assert [p.findtext("label") for p in pages] == ["1", "2"]
    assert (
        pages[0].findtext("p[last()]")
        == "A copper gauge was placed beside the cedar grove."
    )
    # The PDF draws alternating columns. Reading down each column preserves meaning.
    assert [p.text for p in pages[1].findall("p")] == [
        "Western station readings.",
        "The western gauge collected seventeen millimeters.",
        "Level it.",
        "Eastern station readings.",
        "The eastern gauge collected twelve millimeters.",
        "Log the time.",
    ]


def test_mixed_archive_excerpts_prose_and_preserves_physical_pages(
    tmp_path: Path,
) -> None:
    notes = tmp_path / "notes"
    (notes / "guides").mkdir(parents=True)
    shutil.copyfile(PDFS / "field-guide.pdf", notes / "guides" / "manual.PDF")
    (notes / "setup.md").write_text("# Setup\n\nBring the notebook.", encoding="utf-8")
    (notes / "count.txt").write_text("Three stations.", encoding="utf-8")
    output = tmp_path / "survey.tgz"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(notes), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {
            "guides/manual.PDF.xml",
            "setup.md.xml",
            "count.txt.xml",
        }
        member = archive.extractfile("guides/manual.PDF.xml")
        assert member is not None
        root = ET.fromstring(member.read())
    assert (
        root.findtext(".//article-id[@specific-use='corpus-source']")
        == "guides/manual.PDF"
    )
    assert root.findtext(".//article-title") == "manual"
    assert root.findtext(".//abstract[@abstract-type='excerpt']/p") == (
        "Field crews measured overnight rainfall at the cedar grove."
    )
    pages = root.findall("./body/sec")
    assert [s.get("id") for s in pages] == ["page-1", "page-2", "page-3", "page-4"]
    assert pages[1].findtext("p") == "Table of Contents"
    assert not pages[2].findall("p")
    assert pages[3].findtext("p[last()]") == "Stop."


def test_form_text_and_xmp_title(tmp_path: Path) -> None:
    output = tmp_path / "river.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(PDFS / "form-text.pdf"), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    root = ET.parse(output)
    assert root.findtext(".//article-title") == "River log"
    assert (
        root.findtext(".//abstract/p")
        == "Several separate records document the river level."
    )
    assert (
        root.findtext("./body/sec/p[last()]") == "This is the body of the field note."
    )


def _minimal_encrypted_pdf(*, unsupported_filter: bool = False) -> bytes:
    """Build a tiny valid PDF with an /Encrypt dict that triggers pdfminer encryption errors."""
    parts = [b"%PDF-1.4\n"]
    encrypt_dict = (
        b"3 0 obj\n<< /Filter /CustomUnsupported /V 99 /R 9 >>\nendobj\n"
        if unsupported_filter
        else (
            b"3 0 obj\n<< /Filter /Standard /V 1 /R 2 /P -4 /O <"
            + b"00" * 32
            + b"> /U <"
            + b"00" * 32
            + b"> >>\nendobj\n"
        )
    )
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n",
        encrypt_dict,
    ]
    offsets = []
    pos = len(parts[0])
    for obj in objs:
        offsets.append(pos)
        parts.append(obj)
        pos += len(obj)
    xref_pos = pos
    parts.append(b"xref\n0 4\n0000000000 65535 f \n")
    for off in offsets:
        parts.append(f"{off:010d} 00000 n \n".encode())
    parts.append(
        b"trailer\n<< /Size 4 /Root 1 0 R /Encrypt 3 0 R "
        b"/ID [<0123456789abcdef> <0123456789abcdef>] >>\n"
        b"startxref\n" + str(xref_pos).encode() + b"\n%%EOF\n"
    )
    return b"".join(parts)


def test_strict_image_only_pdf_reports_ocr_and_preserves_archive(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.txt").write_text("Existing note.")
    output = tmp_path / "notes.tar.gz"
    args = [
        "corpus",
        "import",
        str(tmp_path),
        "--out",
        str(output),
        "--ocr",
        "off",
        "--strict",
    ]
    runner = CliRunner()
    assert runner.invoke(cli, args).exit_code == 0
    original = output.read_bytes()
    scan = tmp_path / "scan.pdf"
    shutil.copyfile(PDFS / "scan.pdf", scan)
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
    assert str(scan) in result.output
    assert "OCR is needed" in result.output
    assert output.read_bytes() == original


def test_fault_tolerant_pdf_folder_skips_encrypted_scanned_and_corrupt_pdfs(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "pdfs"
    docs.mkdir()
    shutil.copyfile(PDFS / "two-column.pdf", docs / "good.pdf")
    shutil.copyfile(PDFS / "scan.pdf", docs / "scan.pdf")
    (docs / "encrypted.pdf").write_bytes(_minimal_encrypted_pdf())
    (docs / "unsupported_enc.pdf").write_bytes(
        _minimal_encrypted_pdf(unsupported_filter=True)
    )
    (docs / "corrupt.pdf").write_bytes(b"not a valid PDF stream")

    output = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(output), "--ocr", "off"]
    )
    assert result.exit_code == 0, result.output
    assert "encrypted.pdf" in result.output
    assert "password-protected" in result.output
    assert "corrupt.pdf" in result.output
    assert "corrupt PDF" in result.output
    assert "scan.pdf" in result.output
    assert "OCR is needed" in result.output
    assert "Imported 1 document" in result.output
    assert "3 skipped, 1 failed" in result.output

    with tarfile.open(output, "r:") as archive:
        assert archive.getnames() == ["good.pdf.xml"]


@pytest.mark.parametrize(
    "exc",
    [
        AssertionError("malformed CFF table"),
        NotImplementedError("unsupported JBIG2 filter"),
        RecursionError("cyclic PDF objects"),
    ],
)
def test_pdfminer_internal_errors_are_classified_as_corrupt_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    docs = tmp_path / "pdfs"
    docs.mkdir()
    shutil.copyfile(PDFS / "two-column.pdf", docs / "good.pdf")
    shutil.copyfile(PDFS / "two-column.pdf", docs / "malformed.pdf")

    orig_process = corpus_pdf.PDFPageInterpreter.process_page
    orig_extract_pdf = corpus_pdf.extract_pdf
    current_path: list[Path] = []

    def tracking_extract_pdf(path: Path, **kwargs):
        current_path.append(path)
        try:
            return orig_extract_pdf(path, **kwargs)
        finally:
            current_path.pop()

    def failing_process(self, page):
        if current_path and current_path[-1].name == "malformed.pdf":
            raise exc
        return orig_process(self, page)

    monkeypatch.setattr(corpus_pdf, "extract_pdf", tracking_extract_pdf)
    monkeypatch.setattr(corpus_pdf.PDFPageInterpreter, "process_page", failing_process)

    output = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "malformed.pdf" in result.output
    assert "corrupt PDF" in result.output
    with tarfile.open(output, "r:") as archive:
        assert archive.getnames() == ["good.pdf.xml"]


def test_invalid_pdf_reports_a_read_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    output = tmp_path / "broken.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(broken), "--out", str(output)]
    )
    assert result.exit_code != 0
    assert "broken.pdf" in result.output
    assert "corrupt PDF" in result.output
    assert "Cannot read PDF" in result.output
    assert not output.exists()


def test_abstract_continues_across_pages_and_stops_at_next_heading() -> None:
    pages = [
        ["Abstract  The gauge was calibrated in the field.", "1"],
        [
            "Two instruments confirmed the reading.",
            "Field Procedures",
            "Bring a notebook.",
        ],
    ]
    abstract, _ = summary_for_pdf("Gauge calibration", pages)
    assert (
        abstract
        == "The gauge was calibrated in the field. Two instruments confirmed the reading."
    )


def test_excerpt_survives_continued_contents_and_short_notes() -> None:
    pages = [
        ["Contents", "Calibration . . . . . 3"],
        ["2.1 Getting started", "2.2 Which sensors are installed?", "3"],
        [
            "Abstract Data Types",
            "This manual describes the types supported by the reader.",
        ],
    ]
    assert summary_for_pdf("Manual", pages) == (
        None,
        ["This manual describes the types supported by the reader."],
    )
    assert summary_for_pdf("Checklist", [["Stop."]]) == (None, ["Stop."])


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_synthetic_pdf(
    pages: list[tuple[str | None, tuple[float, float, float, float] | None]],
    *,
    title: str | None = None,
) -> bytes:
    """Build a valid multi-page PDF mixing digital text, images, and blank pages.

    Each entry in ``pages`` is ``(text, image_rect)`` on a 600x800 page where
    ``image_rect`` is ``(x, y, width, height)`` or ``None``.
    """
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve object IDs 1 (Catalog) and 2 (Pages)
    add_obj(b"")
    add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    image_id = add_obj(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 "
        b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\n"
        b"stream\n\x00\x00\x00\nendstream"
    )

    page_ids: list[int] = []
    for text, image_rect in pages:
        cmds: list[str] = []
        if image_rect is not None:
            x, y, w, h = image_rect
            cmds.append(f"q {w:g} 0 0 {h:g} {x:g} {y:g} cm /Im0 Do Q")
        if text:
            cmds.append(f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET")
        stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> "
            f"/XObject << /Im0 {image_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    info_ref = b""
    if title is not None:
        info_id = add_obj(f"<< /Title ({_pdf_escape(title)}) >>".encode("latin-1"))
        info_ref = f" /Info {info_id} 0 R".encode("ascii")

    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = (
        b"<< /Type /Pages /Kids [ "
        + kids
        + f" ] /Count {len(page_ids)} >>".encode("ascii")
    )

    parts = [b"%PDF-1.4\n"]
    offsets = [0]
    pos = len(parts[0])
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(pos)
        chunk = f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        parts.append(chunk)
        pos += len(chunk)

    xref_pos = pos
    parts.append(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        parts.append(f"{off:010d} 00000 n \n".encode("ascii"))
    parts.append(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R".encode("ascii")
        + info_ref
        + f" >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return b"".join(parts)


class _StubOCREngine:
    def __init__(self, name: str, text_by_page: dict[int, list[str]]) -> None:
        self.name = name
        self._text_by_page = text_by_page
        self.seen_pages: list[int] = []

    def ocr_image(self, png_bytes: bytes) -> list[str]:
        page_idx = int(png_bytes.decode("ascii").removeprefix("PAGE:"))
        self.seen_pages.append(page_idx)
        return self._text_by_page.get(page_idx, [])


def _stub_renderer(recorded_calls: list[tuple[Path, list[int]]]):
    def _render(path: Path, page_indices: list[int], dpi: int):
        recorded_calls.append((path, list(page_indices)))
        for idx in page_indices:
            yield idx, f"PAGE:{idx}".encode("ascii")

    return _render


def test_page_needs_ocr_heuristics() -> None:
    from text_fetch.corpus_pdf import PageMetrics, page_needs_ocr

    # Blank page and short digital cover without images do not need OCR
    assert (
        page_needs_ocr(PageMetrics(text_chars=0, image_count=0, image_coverage=0.0))
        is False
    )
    assert (
        page_needs_ocr(PageMetrics(text_chars=18, image_count=0, image_coverage=0.0))
        is False
    )
    # Pure image-only page (even a small cropped scan) needs OCR
    assert (
        page_needs_ocr(PageMetrics(text_chars=0, image_count=1, image_coverage=0.04))
        is True
    )
    # Sparse text stamp on a dominant full-page scan needs OCR
    assert (
        page_needs_ocr(PageMetrics(text_chars=12, image_count=1, image_coverage=0.80))
        is True
    )
    # Small logo + short heading does not need OCR
    assert (
        page_needs_ocr(PageMetrics(text_chars=12, image_count=1, image_coverage=0.10))
        is False
    )
    # Digital prose page containing a large figure does not need OCR
    assert (
        page_needs_ocr(PageMetrics(text_chars=120, image_count=1, image_coverage=0.65))
        is False
    )


def test_mixed_pdf_ocrs_only_scanned_pages_and_preserves_physical_page_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5-page synthetic mixed PDF:
    #   page 1: digital prose
    #   page 2: purely image-only scan
    #   page 3: truly blank page (no text, no image)
    #   page 4: full-page scan with only a tiny page number stamp ("4")
    #   page 5: digital prose with a large figure (should NOT trigger OCR)
    mixed_pdf = tmp_path / "mixed.pdf"
    mixed_pdf.write_bytes(
        _build_synthetic_pdf(
            [
                (
                    "Digital page one introduces the sensor calibration protocol for field stations.",
                    None,
                ),
                (None, (40, 100, 520, 620)),
                (None, None),
                ("4", (20, 20, 560, 760)),
                (
                    "Digital page five reports the final measurements and accompanies Figure 2 below.",
                    (50, 50, 500, 450),
                ),
            ],
            title="Mixed Field Report",
        )
    )

    rendered_calls: list[tuple[Path, list[int]]] = []
    engine = _StubOCREngine(
        "tesseract",
        {
            1: ["Appendix A scanned table of rain gauge offsets."],
            3: ["Appendix B scanned calibration certificate."],
        },
    )
    monkeypatch.setattr(
        corpus_pdf,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: _stub_renderer(rendered_calls)(
            path, list(page_indices), dpi
        ),
    )
    monkeypatch.setattr(
        "text_fetch.corpus_ocr.resolve_ocr_engine", lambda *a, **kw: engine
    )

    output = tmp_path / "mixed.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(mixed_pdf), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "0 digital, 1 with OCR, 2 OCR pages via tesseract" in result.output

    # Verify ONLY scanned 0-based indices [1, 3] were rasterized and OCR'd
    assert rendered_calls == [(mixed_pdf, [1, 3])]
    assert engine.seen_pages == [1, 3]

    assert JATSValidator().validate_file(output).status == ValidationStatus.VALID
    root = ET.parse(output)
    assert root.findtext(".//article-title") == "Mixed Field Report"
    pages = root.findall("./body/sec[@sec-type='page']")
    assert [p.get("id") for p in pages] == [
        "page-1",
        "page-2",
        "page-3",
        "page-4",
        "page-5",
    ]
    assert [p.findtext("label") for p in pages] == ["1", "2", "3", "4", "5"]
    assert "sensor calibration protocol" in (pages[0].findtext("p") or "")
    assert pages[1].findtext("p") == "Appendix A scanned table of rain gauge offsets."
    assert pages[2].findall("p") == []
    assert pages[3].findtext("p") == "Appendix B scanned calibration certificate."
    assert "final measurements" in (pages[4].findtext("p") or "")


def test_synthetic_image_only_pdf_and_folder_summary_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    digital = docs / "01_digital.pdf"
    digital.write_bytes(
        _build_synthetic_pdf(
            [
                (
                    "Digital manuscript describing atmospheric pressure measurements.",
                    None,
                )
            ],
            title="Digital Manuscript",
        )
    )
    scanned = docs / "02_scanned.pdf"
    scanned.write_bytes(
        _build_synthetic_pdf(
            [(None, (30, 30, 540, 740)), (None, (30, 30, 540, 740))],
            title="Scanned Report",
        )
    )
    (docs / "03_corrupt.pdf").write_bytes(b"not a pdf")
    (docs / "04_notes.md").write_text("# Notes\n\nField checklist.", encoding="utf-8")

    engine = _StubOCREngine(
        "vision",
        {
            0: ["Abstract: Scanned summary of overnight gauge readings."],
            1: ["Detailed calibration log from the second scanned page."],
        },
    )
    rendered_calls: list[tuple[Path, list[int]]] = []
    monkeypatch.setattr(
        corpus_pdf,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: _stub_renderer(rendered_calls)(
            path, list(page_indices), dpi
        ),
    )
    monkeypatch.setattr(
        "text_fetch.corpus_ocr.resolve_ocr_engine", lambda *a, **kw: engine
    )

    out_tar = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(out_tar)]
    )
    assert result.exit_code == 0, result.output
    assert "Imported 3 documents" in result.output
    assert "PDFs: 1 digital, 1 with OCR, 2 OCR pages via vision" in result.output
    assert "1 failed: 03_corrupt.pdf [corrupt PDF]" in result.output

    # Digital PDF was never rasterized; only scanned PDF pages [0, 1] were.
    assert rendered_calls == [(scanned, [0, 1])]

    with tarfile.open(out_tar, "r:") as archive:
        assert set(archive.getnames()) == {
            "01_digital.pdf.xml",
            "02_scanned.pdf.xml",
            "04_notes.md.xml",
        }
        scanned_member = archive.extractfile("02_scanned.pdf.xml")
        assert scanned_member is not None
        scanned_xml = ET.fromstring(scanned_member.read())
    assert (
        scanned_xml.findtext(".//abstract/p")
        == "Scanned summary of overnight gauge readings."
    )
    assert [p.findtext("label") for p in scanned_xml.findall("./body/sec")] == [
        "1",
        "2",
    ]


def test_ocr_force_ocrs_digital_pages_and_errors_when_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digital = tmp_path / "digital.pdf"
    digital.write_bytes(
        _build_synthetic_pdf(
            [
                ("Garbled embedded text layer on page one.", None),
                ("Garbled embedded text layer on page two.", None),
            ],
            title="Re-OCR Target",
        )
    )

    engine = _StubOCREngine(
        "tesseract",
        {
            0: ["Clean OCR text for page one."],
            1: ["Clean OCR text for page two."],
        },
    )
    from text_fetch import corpus_ocr

    orig_resolve = corpus_ocr.resolve_ocr_engine
    rendered_calls: list[tuple[Path, list[int]]] = []
    monkeypatch.setattr(
        corpus_pdf,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: _stub_renderer(rendered_calls)(
            path, list(page_indices), dpi
        ),
    )
    monkeypatch.setattr(corpus_ocr, "resolve_ocr_engine", lambda *a, **kw: engine)

    out_xml = tmp_path / "forced.xml"
    result = CliRunner().invoke(
        cli,
        ["corpus", "import", str(digital), "--out", str(out_xml), "--ocr", "force"],
    )
    assert result.exit_code == 0, result.output
    assert rendered_calls == [(digital, [0, 1])]
    root = ET.parse(out_xml)
    assert [p.findtext("p") for p in root.findall("./body/sec")] == [
        "Clean OCR text for page one.",
        "Clean OCR text for page two.",
    ]

    # Contradictory flags fail cleanly
    bad = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(digital),
            "--out",
            str(tmp_path / "bad.xml"),
            "--ocr",
            "force",
            "--ocr-engine",
            "off",
        ],
    )
    assert bad.exit_code != 0
    assert "Cannot combine --ocr force with --ocr-engine off" in bad.output

    # --ocr force when no OCR backend is installed fails fast with actionable error
    monkeypatch.setattr(corpus_ocr, "is_rasterizer_available", lambda: False)
    monkeypatch.setattr(corpus_ocr, "resolve_ocr_engine", orig_resolve)
    unavailable = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(digital),
            "--out",
            str(tmp_path / "no_backend.xml"),
            "--ocr",
            "force",
        ],
    )
    assert unavailable.exit_code != 0
    assert "pypdfium2" in unavailable.output
    assert not (tmp_path / "no_backend.xml").exists()


def test_configured_tesseract_engine_does_not_break_non_pdf_or_digital_pdf_auto_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text_fetch import corpus_ocr

    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "text-fetch.toml").write_text(
        '[ocr]\nmode = "auto"\nengine = "tesseract"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(project_dir)
    monkeypatch.delenv("TEXT_FETCH_OCR", raising=False)
    monkeypatch.delenv("TEXT_FETCH_OCR_ENGINE", raising=False)
    monkeypatch.setattr(corpus_ocr, "is_rasterizer_available", lambda: False)
    monkeypatch.setattr(corpus_ocr, "find_tesseract", lambda **_: None)

    # Pure Markdown folder succeeds even when Tesseract/pypdfium2 are not installed
    md_dir = project_dir / "notes"
    md_dir.mkdir()
    (md_dir / "note.md").write_text("# Field Note\n\nBody text.", encoding="utf-8")
    md_out = project_dir / "notes.tar"
    r_md = CliRunner().invoke(
        cli, ["corpus", "import", str(md_dir), "--out", str(md_out)]
    )
    assert r_md.exit_code == 0, r_md.output

    # Pure born-digital PDF folder also succeeds in auto mode without invoking OCR
    pdf_dir = project_dir / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "digital.pdf").write_bytes(
        _build_synthetic_pdf([("Purely digital page with selectable text.", None)])
    )
    pdf_out = project_dir / "pdfs.tar"
    r_pdf = CliRunner().invoke(
        cli, ["corpus", "import", str(pdf_dir), "--out", str(pdf_out)]
    )
    assert r_pdf.exit_code == 0, r_pdf.output
    assert "1 digital, 0 with OCR" in r_pdf.output


def test_real_cli_stderr_emits_mixed_pdf_skipped_ocr_warning_once(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    mixed_pdf = tmp_path / "mixed.pdf"
    mixed_pdf.write_bytes(
        _build_synthetic_pdf(
            [
                ("Digital page one has full selectable prose for retrieval.", None),
                (None, (30, 30, 540, 740)),
            ],
            title="Mixed Subprocess",
        )
    )
    out_xml = tmp_path / "mixed.xml"
    # Force no OCR backend in subprocess via monkeypatched resolve_ocr_engine
    code = (
        "import text_fetch.corpus_ocr as o; "
        "o.resolve_ocr_engine = lambda *a, **kw: None; "
        "from text_fetch.cli import cli; cli()"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "corpus",
            "import",
            str(mixed_pdf),
            "--out",
            str(out_xml),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stderr_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert stderr_lines == [
        "Warning mixed.pdf: skipped OCR on scanned page(s) 2 (no local OCR backend available)"
    ]
    assert "Imported 1 document" in proc.stdout


def test_mixed_pdf_without_ocr_backend_imports_digital_pages_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed_pdf = tmp_path / "mixed.pdf"
    mixed_pdf.write_bytes(
        _build_synthetic_pdf(
            [
                ("Digital page one has full selectable prose for retrieval.", None),
                (None, (30, 30, 540, 740)),
            ],
            title="Mixed Without OCR",
        )
    )
    monkeypatch.setattr(
        "text_fetch.corpus_ocr.resolve_ocr_engine", lambda *a, **kw: None
    )

    out_xml = tmp_path / "mixed.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(mixed_pdf), "--out", str(out_xml)]
    )
    assert result.exit_code == 0, result.output
    assert "skipped OCR on scanned page(s) 2" in result.output
    assert "1 digital, 0 with OCR" in result.output
    root = ET.parse(out_xml)
    pages = root.findall("./body/sec[@sec-type='page']")
    assert [p.findtext("label") for p in pages] == ["1", "2"]
    assert "selectable prose" in (pages[0].findtext("p") or "")
    assert pages[1].findall("p") == []


def test_ocr_page_error_is_fault_tolerant_and_unavailable_error_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text_fetch.corpus_ocr import CorpusOCRPageError, CorpusOCRUnavailableError

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.pdf").write_bytes(
        _build_synthetic_pdf([("Digital good document text here.", None)])
    )
    (docs / "bad_scan.pdf").write_bytes(
        _build_synthetic_pdf([(None, (20, 20, 560, 760))])
    )

    class FailingPageEngine:
        name = "tesseract"

        def ocr_image(self, png_bytes: bytes) -> list[str]:
            raise CorpusOCRPageError("corrupt bitmap on page 1")

    monkeypatch.setattr(
        corpus_pdf,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: ((idx, b"PNG") for idx in page_indices),
    )
    monkeypatch.setattr(
        "text_fetch.corpus_ocr.resolve_ocr_engine", lambda *a, **kw: FailingPageEngine()
    )

    out_tar = tmp_path / "out.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(out_tar)]
    )
    assert result.exit_code == 0, result.output
    assert "bad_scan.pdf" in result.output
    assert "OCR failed" in result.output
    with tarfile.open(out_tar, "r:") as archive:
        assert archive.getnames() == ["good.pdf.xml"]

    # Setup/unavailable error (e.g. missing traineddata) aborts with ClickException
    class BrokenSetupEngine:
        name = "tesseract"

        def ocr_image(self, png_bytes: bytes) -> list[str]:
            raise CorpusOCRUnavailableError("eng.traineddata missing")

    monkeypatch.setattr(
        "text_fetch.corpus_ocr.resolve_ocr_engine", lambda *a, **kw: BrokenSetupEngine()
    )
    fail_res = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(tmp_path / "out2.tar")]
    )
    assert fail_res.exit_code != 0
    assert "eng.traineddata missing" in fail_res.output


def test_ocr_config_file_selects_tesseract_when_cli_flag_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "text-fetch.toml").write_text(
        '[ocr]\nmode = "auto"\nengine = "tesseract"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(project_dir)
    monkeypatch.delenv("TEXT_FETCH_OCR", raising=False)
    monkeypatch.delenv("TEXT_FETCH_OCR_ENGINE", raising=False)

    scan = project_dir / "scan.pdf"
    scan.write_bytes(_build_synthetic_pdf([(None, (20, 20, 560, 760))]))

    seen_engine_requests: list[str] = []

    def fake_resolve(engine_choice="auto", **kwargs):
        seen_engine_requests.append(engine_choice)
        return _StubOCREngine("tesseract", {0: ["OCR from configured tesseract."]})

    monkeypatch.setattr("text_fetch.corpus_ocr.resolve_ocr_engine", fake_resolve)
    monkeypatch.setattr(
        corpus_pdf,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: (
            (idx, f"PAGE:{idx}".encode("ascii")) for idx in page_indices
        ),
    )

    out_xml = project_dir / "scan.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(scan), "--out", str(out_xml)]
    )
    assert result.exit_code == 0, result.output
    assert seen_engine_requests == ["tesseract"]
    assert "OCR from configured tesseract." in out_xml.read_text(encoding="utf-8")

    # Explicit --ocr-engine auto overrides the config file
    seen_engine_requests.clear()
    res_override = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(scan),
            "--out",
            str(project_dir / "scan2.xml"),
            "--ocr-engine",
            "auto",
        ],
    )
    assert res_override.exit_code == 0, res_override.output
    assert seen_engine_requests == ["auto"]


@pytest.mark.skipif(
    not (is_rasterizer_available() and is_vision_available()),
    reason="requires optional chatty-text-fetch[ocr-macos] extra on macOS 14+",
)
def test_live_apple_vision_ocrs_scan_fixture(tmp_path: Path) -> None:
    # The 36 ppi scan.pdf tests scan detection but is too coarse for reliable OCR.
    out_xml = tmp_path / "scan_live.xml"
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(PDFS / "vision-scan.pdf"),
            "--out",
            str(out_xml),
            "--ocr",
            "auto",
            "--ocr-engine",
            "vision",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "1 with OCR, 1 OCR page via vision" in result.output
    assert JATSValidator().validate_file(out_xml).status == ValidationStatus.VALID
    root = ET.parse(out_xml)
    page_text = (root.findtext("./body/sec[@id='page-1']/p") or "").lower()
    assert "pixels" in page_text and "page" in page_text
