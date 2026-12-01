"""Tests for PDF batch processing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, call, patch
from xml.etree import ElementTree

import pytest
from click.testing import CliRunner
from text_fetch.cli import cli
from text_fetch.grobid import GROBIDClient, get_default_xslt_path
from text_fetch.pdf import (
    PDFProcessingResult,
    _parse_tei_metadata,
    find_pdfs,
    process_pdf_batch,
)
from text_fetch.pmc import ValidationStatus
from text_fetch.workspace import Workspace


class TestFindPdfs:
    """Tests for find_pdfs function."""

    def test_finds_pdfs_recursively(self, tmp_path: Path) -> None:
        """Finds PDFs in nested directories."""
        (tmp_path / "a.pdf").touch()
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.pdf").touch()

        pdfs = find_pdfs(tmp_path)

        assert len(pdfs) == 2
        assert any(p.name == "a.pdf" for p in pdfs)
        assert any(p.name == "b.pdf" for p in pdfs)

    def test_ignores_non_pdf(self, tmp_path: Path) -> None:
        """Ignores non-PDF files."""
        (tmp_path / "doc.txt").touch()
        (tmp_path / "image.png").touch()
        (tmp_path / "real.pdf").touch()

        pdfs = find_pdfs(tmp_path)

        assert len(pdfs) == 1
        assert pdfs[0].name == "real.pdf"

    def test_empty_directory(self, tmp_path: Path) -> None:
        """Returns empty list for empty directory."""
        pdfs = find_pdfs(tmp_path)
        assert pdfs == []

    def test_deeply_nested(self, tmp_path: Path) -> None:
        """Finds PDFs in deeply nested directories."""
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "deep.pdf").touch()

        pdfs = find_pdfs(tmp_path)

        assert len(pdfs) == 1
        assert pdfs[0].name == "deep.pdf"


class TestParseTeiMetadata:
    """Tests for TEI metadata parsing."""

    def test_extracts_basic_fields(self) -> None:
        """Extracts DOI, title, author from TEI."""
        tei = """<?xml version="1.0"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader>
            <fileDesc>
              <titleStmt>
                <title>Test Paper Title</title>
              </titleStmt>
            </fileDesc>
            <sourceDesc>
              <biblStruct>
                <analytic>
                  <author>
                    <persName><surname>Smith</surname></persName>
                  </author>
                  <idno type="DOI">10.1234/test</idno>
                </analytic>
                <monogr>
                  <imprint><date when="2024"/></imprint>
                </monogr>
              </biblStruct>
            </sourceDesc>
          </teiHeader>
        </TEI>"""

        metadata = _parse_tei_metadata(tei)

        assert metadata["DOI"] == "10.1234/test"
        assert metadata["first_author"] == "Smith"
        assert metadata["year"] == "2024"

    def test_handles_missing_fields(self) -> None:
        """Returns empty dict for minimal TEI."""
        tei = """<?xml version="1.0"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0"/>"""

        metadata = _parse_tei_metadata(tei)

        assert metadata == {}

    def test_extracts_pmid_pmcid(self) -> None:
        """Extracts PMID and PMCID when present."""
        tei = """<?xml version="1.0"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader>
            <sourceDesc>
              <biblStruct>
                <analytic>
                  <idno type="PMID">12345678</idno>
                  <idno type="PMCID">PMC9876543</idno>
                </analytic>
              </biblStruct>
            </sourceDesc>
          </teiHeader>
        </TEI>"""

        metadata = _parse_tei_metadata(tei)

        assert metadata["PMID"] == "12345678"
        assert metadata["PMCID"] == "PMC9876543"

    def test_extracts_journal(self) -> None:
        """Extracts journal title."""
        tei = """<?xml version="1.0"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader>
            <sourceDesc>
              <biblStruct>
                <monogr>
                  <title level="j">Nature Methods</title>
                </monogr>
              </biblStruct>
            </sourceDesc>
          </teiHeader>
        </TEI>"""

        metadata = _parse_tei_metadata(tei)

        assert metadata["journal"] == "Nature Methods"


class TestPDFProcessingResult:
    """Tests for PDFProcessingResult dataclass."""

    def test_to_dict(self) -> None:
        """Converts to dictionary."""
        result = PDFProcessingResult(
            pdf_path="/path/to/paper.pdf",
            sha1="abc123",
            source="grobid-fulltext",
            validation=ValidationStatus.VALID,
            metadata={"DOI": "10.1234/test"},
            notes=["test_note"],
            tei_xml="<TEI/>",
        )

        d = result.to_dict()

        assert d["pdf_path"] == "/path/to/paper.pdf"
        assert d["sha1"] == "abc123"
        assert d["source"] == "grobid-fulltext"
        assert d["validation"] == "valid"
        assert d["metadata"]["DOI"] == "10.1234/test"
        assert "test_note" in d["notes"]
        assert "tei_xml" not in d

    def test_default_values(self) -> None:
        """Default values are set correctly."""
        result = PDFProcessingResult(
            pdf_path="/test.pdf",
            sha1="xyz",
        )

        assert result.source == "unknown"
        assert result.validation == ValidationStatus.INCOMPLETE
        assert result.metadata == {}
        assert result.notes == []


class TestProcessPdfBatch:
    """Tests for process_pdf_batch function."""

    def test_creates_output_structure(self, tmp_path: Path) -> None:
        """Creates valid/ and incomplete/ directories."""
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(b"%PDF-1.4 test content")

        out_dir = tmp_path / "output"

        with patch("text_fetch.pdf.GROBIDClient") as mock_grobid:
            mock_grobid.return_value.process_pdf.return_value = None

            result = process_pdf_batch(
                pdf_dir=pdf_dir,
                output_dir=out_dir,
                grobid_url="http://localhost:8070",
            )

        assert (out_dir / "valid").is_dir()
        assert (out_dir / "incomplete").is_dir()
        assert result["total"] == 1

    def test_empty_directory(self, tmp_path: Path) -> None:
        """Returns zero counts for empty directory."""
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()

        out_dir = tmp_path / "output"

        result = process_pdf_batch(
            pdf_dir=pdf_dir,
            output_dir=out_dir,
        )

        assert result["total"] == 0
        assert result["valid"] == 0
        assert result["errors"] == 0

    def test_progress_callback(self, tmp_path: Path) -> None:
        """Progress callback is called."""
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(b"%PDF-1.4")

        out_dir = tmp_path / "output"
        calls: list[tuple[str, int, int]] = []

        def callback(name: str, current: int, total: int) -> None:
            calls.append((name, current, total))

        with patch("text_fetch.pdf.GROBIDClient") as mock_grobid:
            mock_grobid.return_value.process_pdf.return_value = None

            process_pdf_batch(
                pdf_dir=pdf_dir,
                output_dir=out_dir,
                progress_callback=callback,
            )

        assert len(calls) == 1
        assert calls[0][0] == "test.pdf"
        assert calls[0][1] == 1
        assert calls[0][2] == 1

    def test_tei_caching(
        self, tmp_path: Path, sample_tei_xml: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cold and a warm cache produce the same JATS with one submission."""
        monkeypatch.chdir(tmp_path)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(b"%PDF-1.4")

        out_dir = tmp_path / "output"

        with patch.object(
            GROBIDClient, "process_pdf", return_value=sample_tei_xml
        ) as extract:
            first = process_pdf_batch(pdf_dir, out_dir)["results"][0]
            assert first["source"] == "grobid-fulltext"
            assert first["validation"] == "valid"
            assert Path(first["tei_path"]).read_text(encoding="utf-8") == sample_tei_xml
            jats_path = Path(first["jats_path"])
            original = jats_path.read_bytes()
            jats_path.unlink()

            second = process_pdf_batch(pdf_dir, out_dir)["results"][0]

        extract.assert_called_once()
        assert second["source"] == "cache"
        assert second["metadata"]["title"] == "Sample Paper Title"
        assert Path(second["jats_path"]).read_bytes() == original
        assert "tei_xml" not in second

    def test_local_stylesheet_still_overrides_bundled_default(
        self,
        tmp_path: Path,
        sample_pdf_path: Path,
        sample_tei_xml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        Path("tei2jats.xsl").write_text(
            """<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">
                <xsl:template match="/"><article stylesheet="local"/></xsl:template>
            </xsl:stylesheet>""",
            encoding="utf-8",
        )
        with patch.object(GROBIDClient, "process_pdf", return_value=sample_tei_xml):
            result = process_pdf_batch(sample_pdf_path.parent, tmp_path / "out")

        article = ElementTree.parse(result["results"][0]["jats_path"]).getroot()
        assert article.get("stylesheet") == "local"

    def test_cache_write_failure_still_converts(
        self, tmp_path: Path, sample_pdf_path: Path, sample_tei_xml: str
    ) -> None:
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "tei_cache").touch()
        with patch.object(
            GROBIDClient, "process_pdf", return_value=sample_tei_xml
        ) as extract:
            stats = process_pdf_batch(
                sample_pdf_path.parent,
                out_dir,
                xslt_path=get_default_xslt_path(),
                ocr=True,
            )

        extract.assert_called_once_with(
            sample_pdf_path.read_bytes(), full_text=True, ocr=True
        )
        assert stats["valid"] == 1
        result = stats["results"][0]
        assert result["tei_path"] is None
        assert any(note.startswith("tei_save_error:") for note in result["notes"])
        assert (
            ElementTree.parse(result["jats_path"]).findtext(".//{*}body/{*}p")
            == "This is the body text."
        )

    def test_partial_cache_write_allows_retry(
        self, tmp_path: Path, sample_pdf_path: Path, sample_tei_xml: str
    ) -> None:
        out_dir = tmp_path / "out"
        write_text = Path.write_text

        def interrupt_cache(path, data, **kwargs):
            if data == sample_tei_xml:
                write_text(path, data[:8], **kwargs)
                raise OSError("disk full")
            return write_text(path, data, **kwargs)

        with patch.object(
            GROBIDClient, "process_pdf", return_value=sample_tei_xml
        ) as extract:
            with patch.object(Path, "write_text", interrupt_cache):
                first = process_pdf_batch(sample_pdf_path.parent, out_dir, ocr=True)
            assert first["valid"] == 1
            assert first["results"][0]["tei_path"] is None
            assert list((out_dir / "tei_cache").iterdir()) == []
            second = process_pdf_batch(sample_pdf_path.parent, out_dir, ocr=True)

        assert second["valid"] == 1
        assert extract.call_count == 2
        cache = Path(second["results"][0]["tei_path"])
        assert cache.read_text(encoding="utf-8") == sample_tei_xml

    def test_replaces_truncated_legacy_cache(
        self, tmp_path: Path, sample_pdf_path: Path, sample_tei_xml: str
    ) -> None:
        out_dir = tmp_path / "out"
        with patch.object(
            GROBIDClient, "process_pdf", return_value=sample_tei_xml
        ) as extract:
            first = process_pdf_batch(sample_pdf_path.parent, out_dir)
            cache = Path(first["results"][0]["tei_path"])
            cache.write_bytes(b"<TEI")
            retry = process_pdf_batch(sample_pdf_path.parent, out_dir)

        assert retry["valid"] == 1
        assert extract.call_count == 2
        assert cache.read_text(encoding="utf-8") == sample_tei_xml
        assert any(
            note.startswith("tei_cache_read_error:")
            for note in retry["results"][0]["notes"]
        )

    def test_malformed_grobid_response_is_not_cached(
        self, tmp_path: Path, sample_pdf_path: Path
    ) -> None:
        out_dir = tmp_path / "out"
        with patch.object(GROBIDClient, "process_pdf", return_value="<TEI") as extract:
            stats = process_pdf_batch(sample_pdf_path.parent, out_dir)

        extract.assert_called_once()
        assert stats["errors"] == 1
        result = stats["results"][0]
        assert result["tei_path"] is None
        assert result["jats_path"] is None
        assert any(note.startswith("invalid_tei_xml:") for note in result["notes"])
        assert not list(out_dir.rglob("*.xml"))

    @pytest.mark.parametrize("in_workspace", [False, True], ids=["plain", "workspace"])
    def test_interrupted_jats_write_preserves_previous_article(
        self, tmp_path: Path, sample_pdf_path: Path, in_workspace: bool
    ) -> None:
        out_dir = tmp_path / "out"
        ws = Workspace.init(out_dir) if in_workspace else None
        tei = '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><p>Passage.</p></body></text></TEI>'
        write_text = Path.write_text

        def interrupt_write(path, data, **kwargs):
            write_text(path, data[:8], **kwargs)
            raise OSError("disk full")

        with patch.object(GROBIDClient, "process_pdf", return_value=tei):
            first = process_pdf_batch(
                sample_pdf_path.parent, out_dir, ws, save_tei=False
            )
            destination = Path(first["results"][0]["jats_path"])
            original = destination.read_bytes()
            with patch.object(Path, "write_text", interrupt_write):
                stats = process_pdf_batch(
                    sample_pdf_path.parent, out_dir, ws, save_tei=False
                )

        assert stats["errors"] == 1
        assert stats["valid"] == stats["incomplete"] == 0
        assert stats["results"][0]["jats_path"] is None
        assert destination.read_bytes() == original

    @patch("text_fetch.pdf.GROBIDClient")
    def test_handles_grobid_failure(
        self, mock_grobid_class: MagicMock, tmp_path: Path
    ) -> None:
        """Handles GROBID processing failure."""
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(b"%PDF-1.4")

        out_dir = tmp_path / "output"

        mock_grobid = MagicMock()
        mock_grobid_class.return_value = mock_grobid
        mock_grobid.process_pdf.return_value = None

        result = process_pdf_batch(
            pdf_dir=pdf_dir,
            output_dir=out_dir,
        )

        assert result["errors"] == 1
        assert result["valid"] == 0


class TestCliPdfBatch:
    """Tests for text-fetch pdf batch CLI command."""

    def test_no_tei_submits_each_scan_once_and_keeps_ocr_body(
        self, tmp_path: Path, minimal_tei_xml: str
    ) -> None:
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        out_dir = tmp_path / "out"
        names = ["first", "second"]
        for name in names:
            (pdf_dir / f"{name}.pdf").write_bytes(name.encode())

        def scanned_tei(pdf: bytes, full_text: bool = True, ocr: bool = False) -> str:
            if not ocr:
                return minimal_tei_xml
            name = pdf.decode()
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
                <teiHeader><fileDesc><titleStmt><title>{name}</title></titleStmt></fileDesc></teiHeader>
                <text><body><p>OCR passage from {name}.</p></body></text>
            </TEI>"""

        with patch.object(
            GROBIDClient, "process_pdf", side_effect=scanned_tei
        ) as extract:
            result = CliRunner().invoke(
                cli,
                [
                    "pdf",
                    "batch",
                    "--dir",
                    str(pdf_dir),
                    "--out",
                    str(out_dir),
                    "--no-tei",
                    "--ocr",
                ],
            )

        assert result.exit_code == 0, result.output
        assert extract.call_args_list == [
            call(name.encode(), full_text=True, ocr=True) for name in names
        ]
        assert not (out_dir / "tei_cache").exists()
        articles = [
            ElementTree.parse(path) for path in (out_dir / "valid").glob("*.xml")
        ]
        assert {article.findtext(".//{*}body/{*}p") for article in articles} == {
            f"OCR passage from {name}." for name in names
        }

    def test_pdf_batch_help(self) -> None:
        """pdf batch shows help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["pdf", "batch", "--help"])

        assert result.exit_code == 0
        assert "--dir" in result.output
        assert "--out" in result.output
        assert "--grobid-url" in result.output

    def test_pdf_batch_requires_dir(self) -> None:
        """pdf batch requires --dir option."""
        runner = CliRunner()
        result = runner.invoke(cli, ["pdf", "batch", "--out", "/tmp/out"])

        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    def test_pdf_batch_requires_out(self) -> None:
        """pdf batch requires --out option."""
        runner = CliRunner()
        result = runner.invoke(cli, ["pdf", "batch", "--dir", "."])

        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    def test_pdf_batch_no_pdfs_found(self, tmp_path: Path) -> None:
        """pdf batch handles empty directory."""
        pdf_dir = tmp_path / "empty"
        pdf_dir.mkdir()
        out_dir = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["pdf", "batch", "--dir", str(pdf_dir), "--out", str(out_dir)],
        )

        assert result.exit_code == 0
        assert "No PDF files found" in result.output
