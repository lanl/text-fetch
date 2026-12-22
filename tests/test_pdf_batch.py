"""Tests for PDF batch processing."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch
from xml.etree import ElementTree

import pytest
from click.testing import CliRunner

from text_fetch import workspace as workspace_module
from text_fetch.cli import cli
from text_fetch.common import sha1_of_file
from text_fetch.grobid import GROBIDClient, get_default_xslt_path
from text_fetch.ocr import OCRUnavailableError
from text_fetch.pdf import (
    PDFProcessingResult,
    _parse_tei_metadata,
    find_pdfs,
    process_pdf_batch,
)
from text_fetch.pmc import JATSValidator, ValidationStatus
from text_fetch.preprint_files import owns_legacy_pdf_name
from text_fetch.workspace import Workspace


def _indexed_file(ws: Workspace, doi: str) -> str:
    entry = ws.doi_index.get(doi)
    assert entry is not None, doi
    name = entry["file"]
    assert isinstance(name, str)
    return name


def _owner_file(ws: Workspace, doi: str) -> Path:
    path = ws.doi_owner_file(doi)
    assert path is not None, doi
    return path


def test_reclaim_killed_batch_without_touching_live_extractions(tmp_path):
    ws = Workspace.init(tmp_path / "workspace")
    script = """
import sys
from pathlib import Path
from text_fetch.workspace import Workspace

ws = Workspace.load(sys.argv[1])
with ws.pdf_batch_stage() as stage:
    (stage / "0.xml").write_bytes(b"staged")
    print(stage, flush=True)
    sys.stdin.readline()
"""
    legacy = ws.meta_dir / "pdf-batch-oldstage"
    legacy.mkdir()
    with subprocess.Popen(
        [sys.executable, "-c", script, str(ws.path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            stage = Path(child.stdout.readline().strip())
            with ws.pdf_batch_stage() as concurrent:
                assert (stage / "0.xml").read_bytes() == b"staged"
                assert concurrent != stage
            child.kill()
            child.wait(timeout=10)
            assert stage.is_dir()
            with ws.pdf_batch_stage() as recovered:
                assert recovered.is_dir()
                assert not stage.exists()
                assert legacy.is_dir()
        finally:
            child.kill()


def test_inaccessible_or_shared_stage_marker_is_left_alone(tmp_path, monkeypatch):
    ws = Workspace.init(tmp_path / "workspace")
    inaccessible = ws.meta_dir / "pdf-batch-run-inaccessible"
    shared = ws.meta_dir / "pdf-batch-run-shared"
    inaccessible.mkdir()
    shared.mkdir()
    source = tmp_path / "original"
    source.write_bytes(b"preserve")
    (shared / "active.lock").hardlink_to(source)
    lstat = Path.lstat

    def inspect(path):
        if path == inaccessible / "active.lock":
            raise PermissionError(path)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", inspect)
    with ws.pdf_batch_stage() as stage:
        assert stage.is_dir()
        assert source.read_bytes() == b"preserve"
        assert shared.is_dir()
        assert inaccessible.is_dir()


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

    @pytest.mark.parametrize(
        "workspace_mode", [False, True], ids=["plain", "workspace"]
    )
    def test_short_digest_collision_keeps_both_pdfs(self, tmp_path, workspace_mode):
        inputs = tmp_path / "pdfs"
        out = tmp_path / "out"
        ws = Workspace.init(out) if workspace_mode else None
        for suffix in ["13242", "61658"]:
            file = inputs / suffix / "paper.pdf"
            file.parent.mkdir(parents=True)
            file.write_bytes(f"%PDF-1.4 {suffix}".encode())
            assert sha1_of_file(str(file)).startswith("bd49d559")

        def extract(data, **opts):
            suffix = data.decode().split()[-1]
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>
                <titleStmt><title>{suffix}</title></titleStmt><sourceDesc><idno type="DOI">10.1234/{suffix}</idno></sourceDesc>
                </fileDesc></teiHeader></TEI>"""

        with patch.object(GROBIDClient, "process_pdf", side_effect=extract) as submit:
            result = process_pdf_batch(inputs, out, ws)
            repeat = process_pdf_batch(inputs, out, ws)
        assert submit.call_count == 2
        assert result["valid"] == 2
        assert len(list((out / "valid").glob("*.xml"))) == 2
        paths = [Path(record["jats_path"]) for record in result["results"]]
        assert {
            ElementTree.parse(p).findtext(".//{*}article-title") for p in paths
        } == {"13242", "61658"}
        if ws:
            assert repeat["duplicates_skipped"] == 2
            assert set(ws.doi_index) == {"10.1234/13242", "10.1234/61658"}
            assert ws.manifest.statistics["total_valid"] == 2

    def test_non_tei_responses_and_cache_entries_are_retried(
        self, tmp_path, sample_pdf_path, sample_tei_xml
    ):
        out = tmp_path / "out"
        with patch.object(
            GROBIDClient,
            "process_pdf",
            side_effect=["<html>Proxy busy</html>", sample_tei_xml, sample_tei_xml],
        ) as submit:
            first = process_pdf_batch(sample_pdf_path.parent, out)
            assert first["errors"] == 1
            assert first["results"][0]["tei_path"] is None
            second = process_pdf_batch(sample_pdf_path.parent, out)
            cache = Path(second["results"][0]["tei_path"])
            cache.write_text("<TEI/>", encoding="utf-8")
            third = process_pdf_batch(sample_pdf_path.parent, out)
        assert submit.call_count == 3
        assert second["valid"] == third["valid"] == 1
        assert cache.read_text(encoding="utf-8") == sample_tei_xml

    @pytest.mark.parametrize("new_doi", ["unchanged", "corrected", "absent"])
    @pytest.mark.usefixtures("ocrmypdf_on_path")
    def test_upgrades_legacy_windows_pdf_index_on_another_platform(
        self, tmp_path, sample_pdf_path, sample_tei_xml, new_doi
    ):
        import json

        ws = Workspace.init(tmp_path / "ws")
        digest = sha1_of_file(str(sample_pdf_path))
        name = f"{sample_pdf_path.stem}.{digest[:8]}.jats.xml"
        doi = _parse_tei_metadata(sample_tei_xml)["DOI"]
        ws.add_file("<old/>", doi, "pdf", "s", False, name)
        path = ws.meta_dir / ws.DOI_INDEX_FILE
        rows = json.loads(path.read_bytes())
        rows[doi.lower()]["file"] = "incomplete\\" + name
        path.write_text(json.dumps(rows), encoding="utf-8")
        if new_doi != "unchanged":
            ws.record_search(
                {"source": "pdf"},
                "text-fetch pdf batch",
                {
                    "results": [
                        {
                            "jats_path": "C:\\old-workspace\\incomplete\\" + name,
                            "sha1": digest,
                        }
                    ]
                },
            )
        tei = sample_tei_xml
        if new_doi == "corrected":
            tei = tei.replace(doi, "10.1234/corrected")
        elif new_doi == "absent":
            tei = tei.replace(doi, "")
        with patch.object(GROBIDClient, "process_pdf", return_value=tei):
            result = process_pdf_batch(sample_pdf_path.parent, ws.path, ws, ocr=True)
        assert result["valid"] == 1
        assert not list(ws.incomplete_dir.glob("*.xml"))
        if new_doi == "absent":
            assert set(ws.doi_index) == set()
        else:
            wanted = doi if new_doi == "unchanged" else "10.1234/corrected"
            assert set(ws.doi_index) == {wanted.lower()}
            assert ws.doi_index.get(wanted)["file"] == f"valid/{name}"
            assert ws.doi_index.get(wanted)["pdf_sha1"] == digest

    @pytest.mark.parametrize(
        "prior_record", [False, True], ids=["index-only", "with-history"]
    )
    def test_one_pdf_cannot_claim_a_legacy_prefix_from_an_earlier_batch(
        self, tmp_path, sample_tei_xml, prior_record
    ):
        import hashlib

        ws = Workspace.init(tmp_path / "ws")
        old_bytes = b"%PDF-1.4 13242"
        new_bytes = b"%PDF-1.4 61658"
        first = hashlib.sha1(old_bytes).hexdigest()
        new = hashlib.sha1(new_bytes).hexdigest()
        assert first[:8] == new[:8]
        old_name = f"paper.{first[:8]}.jats.xml"
        old = ws.add_file("<earlier/>", "10.1234/first", "pdf", "s", False, old_name)
        pdf_dir = tmp_path / "later-inputs"
        pdf_dir.mkdir()
        (pdf_dir / "paper.pdf").write_bytes(new_bytes)
        kw = {}
        if prior_record:
            cache = ws.path / "tei_cache" / f"paper.{first[:8]}.tei.xml"
            cache.parent.mkdir()
            cache.write_text(
                sample_tei_xml.replace(
                    _parse_tei_metadata(sample_tei_xml)["DOI"], "10.1234/first"
                ),
                encoding="utf-8",
            )
            ws.record_search(
                {"source": "pdf"},
                "text-fetch pdf batch",
                {
                    "results": [
                        {"sha1": first, "jats_path": str(old), "tei_path": str(cache)}
                    ]
                },
            )
            kw["legacy_tei_mode"] = "fulltext"
        tei = sample_tei_xml.replace(
            _parse_tei_metadata(sample_tei_xml)["DOI"], "10.1234/later"
        )
        with patch.object(GROBIDClient, "process_pdf", return_value=tei) as submit:
            result = process_pdf_batch(pdf_dir, ws.path, ws, **kw)
        submit.assert_called_once()
        assert result["valid"] == 1
        assert old.read_text() == "<earlier/>"
        assert Path(result["results"][0]["jats_path"]).name == f"{new}.jats.xml"
        assert set(ws.doi_index) == {"10.1234/first", "10.1234/later"}
        assert ws.manifest.statistics["total_incomplete"] == 1
        assert ws.manifest.statistics["total_valid"] == 1

    @pytest.mark.parametrize(
        "workspace_mode", [False, True], ids=["plain", "workspace"]
    )
    @pytest.mark.parametrize("change", ["ocr", "fulltext"])
    @pytest.mark.usefixtures("ocrmypdf_on_path")
    def test_changed_mode_reclassifies_one_article(
        self, tmp_path, sample_pdf_path, workspace_mode, change
    ):
        out = tmp_path / "out"
        ws = Workspace.init(out) if workspace_mode else None
        doi = "10.1234/scan"
        initial = {"prefer_fulltext": change != "fulltext"}
        upgraded = {"ocr": change == "ocr"}

        def extract(pdf, full_text, ocr):
            body = (
                "Visible in the enhanced scan. " * 40
                if (ocr if change == "ocr" else full_text)
                else ""
            )
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
                <teiHeader><fileDesc><sourceDesc><biblStruct><analytic><idno type="DOI">{doi}</idno>
                </analytic></biblStruct></sourceDesc></fileDesc></teiHeader>
                <text><body><p>{body}</p></body></text></TEI>"""

        with patch.object(GROBIDClient, "process_pdf", side_effect=extract) as submit:
            first = process_pdf_batch(sample_pdf_path.parent, out, ws, **initial)
            assert first["incomplete"] == 1
            second = process_pdf_batch(sample_pdf_path.parent, out, ws, **upgraded)
            assert (
                second["valid"],
                second["duplicates_skipped"],
                second["errors"],
            ) == (1, 0, 0)
            current = Path(second["results"][0]["jats_path"])
            assert "enhanced scan" in "".join(
                ElementTree.parse(current).getroot().itertext()
            )
            assert not list((out / "incomplete").glob("*.xml"))
            assert list((out / "valid").glob("*.xml")) == [current]
            # The previous extraction is still cached. Returning to its mode
            # reverses the class without submitting the PDF a third time.
            third = process_pdf_batch(sample_pdf_path.parent, out, ws, **initial)

        assert submit.call_count == 2
        assert third["results"][0]["source"] == "cache"
        assert third["incomplete"] == 1
        assert not list((out / "valid").glob("*.xml"))
        final = Path(third["results"][0]["jats_path"])
        assert list((out / "incomplete").glob("*.xml")) == [final]
        if ws:
            ws = Workspace.load(out)
            assert Path(ws.doi_index.get(doi)["file"]) == final.relative_to(out)
            assert ws.manifest.statistics["unique_dois"] == 1
            assert ws.manifest.statistics["total_valid"] == 0
            assert ws.manifest.statistics["total_incomplete"] == 1

    @pytest.mark.usefixtures("ocrmypdf_on_path")
    def test_pdf_extraction_keeps_another_sources_doi(
        self, tmp_path, sample_pdf_path, sample_tei_xml
    ):
        ws = Workspace.init(tmp_path / "ws")
        doi = _parse_tei_metadata(sample_tei_xml)["DOI"]
        old = ws.add_file("<from-pmc/>", doi, "pmc", "s", False, "PMC1.xml")
        with patch.object(GROBIDClient, "process_pdf", return_value=sample_tei_xml):
            result = process_pdf_batch(sample_pdf_path.parent, ws.path, ws, ocr=True)
        assert (result["duplicates_skipped"], result["valid"], result["errors"]) == (
            1,
            0,
            0,
        )
        assert old.read_text() == "<from-pmc/>"
        assert not list(ws.valid_dir.glob("*.xml"))
        assert ws.doi_index.get(doi)["source"] == "pmc"

    @pytest.mark.usefixtures("ocrmypdf_on_path")
    def test_unmarked_tei_requires_its_original_mode(
        self, tmp_path, sample_pdf_path, sample_tei_xml
    ):
        out = tmp_path / "out"
        cache_dir = out / "tei_cache"
        cache_dir.mkdir(parents=True)
        sha1 = sha1_of_file(str(sample_pdf_path))
        legacy = cache_dir / f"{sample_pdf_path.stem}.{sha1[:8]}.tei.xml"
        legacy.write_text(sample_tei_xml, encoding="utf-8")
        with patch.object(GROBIDClient, "process_pdf", return_value=None) as offline:
            mismatched = process_pdf_batch(
                sample_pdf_path.parent, out, ocr=True, legacy_tei_mode="header"
            )
            assert mismatched["errors"] == 1
            offline.assert_called_once()
            run = CliRunner().invoke(
                cli,
                [
                    "pdf",
                    "batch",
                    "--dir",
                    str(sample_pdf_path.parent),
                    "--out",
                    str(out),
                    "--header-only",
                    "--legacy-tei-mode",
                    "header",
                ],
            )
            assert run.exit_code == 0, run.output
            assert "Valid: 1" in run.output
            warm = process_pdf_batch(sample_pdf_path.parent, out, prefer_fulltext=False)
            assert warm["valid"] == 1
            assert warm["results"][0]["source"] == "cache"
            assert offline.call_count == 1
        assert legacy.read_text(encoding="utf-8") == sample_tei_xml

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

    @pytest.mark.usefixtures("ocrmypdf_on_path")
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

    @pytest.mark.usefixtures("ocrmypdf_on_path")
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


class TestPdfBatchOCR:
    """With OCR, each PDF goes through OCRmyPDF before GROBID."""

    URL = "http://localhost:8070/api/processFulltextDocument"

    @staticmethod
    def _pdfs(tmp_path: Path, names: list[str]) -> Path:
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        for name in names:
            (pdf_dir / f"{name}.pdf").write_bytes(f"%PDF-1.4 {name}".encode())
        return pdf_dir

    @staticmethod
    def _tei(request, context) -> str:
        """A TEI document whose title and DOI name the PDF GROBID received."""
        body = request.body.decode("latin-1")
        name = body.split("%PDF-1.4 ")[1].split()[0]
        ocrd = "ocr" if "OCR:%PDF-1.4" in body else "plain"
        return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>
            <titleStmt><title>{name} {ocrd}</title></titleStmt>
            <sourceDesc><idno type="DOI">10.1234/{name}</idno></sourceDesc>
            </fileDesc></teiHeader></TEI>"""

    @pytest.mark.usefixtures("no_rate_limit")
    def test_grobid_gets_the_ocrd_pdf_and_reruns_use_the_cache(
        self, tmp_path, requests_mock, fake_ocrmypdf
    ) -> None:
        pdf_dir = self._pdfs(tmp_path, ["scan"])
        requests_mock.post(self.URL, text=self._tei)
        out = tmp_path / "out"

        first = process_pdf_batch(pdf_dir, out, ocr=True)
        [record] = first["results"]
        assert first["errors"] == 0
        assert record["metadata"]["title"] == "scan ocr"
        assert Path(record["tei_path"]).name.endswith(".fulltext-ocrmypdf.tei.xml")
        assert b"OCR:%PDF-1.4 scan" in requests_mock.last_request.body

        second = process_pdf_batch(pdf_dir, out, ocr=True)
        assert second["results"][0]["source"] == "cache"
        assert fake_ocrmypdf.inputs == [b"%PDF-1.4 scan"]
        assert requests_mock.call_count == 1

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize(
        "workspace_mode", [False, True], ids=["plain", "workspace"]
    )
    def test_ocr_failure_sends_the_original_and_retries_next_run(
        self, tmp_path, requests_mock, fake_ocrmypdf, workspace_mode
    ) -> None:
        """A file OCRmyPDF can't process still gets extracted, with a note."""
        pdf_dir = self._pdfs(tmp_path, ["locked", "scan"])
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 locked"] = [8]
        requests_mock.post(self.URL, text=self._tei)
        out = tmp_path / "out"
        ws = Workspace.init(out) if workspace_mode else None

        first = process_pdf_batch(pdf_dir, out, ws, ocr=True)
        records = {Path(r["pdf_path"]).stem: r for r in first["results"]}
        assert first["errors"] == 0
        assert records["locked"]["metadata"]["title"] == "locked plain"
        assert records["locked"]["notes"][0].startswith(
            "ocr_failed:OCRmyPDF exited with code 8"
        )
        # Cached as a plain extraction, not as OCR output, so the next run
        # tries OCR again.
        assert records["locked"]["tei_path"].endswith(".fulltext.tei.xml")
        assert records["scan"]["metadata"]["title"] == "scan ocr"
        assert records["scan"]["notes"] == []

        second = process_pdf_batch(pdf_dir, out, ws, ocr=True)
        records = {Path(r["pdf_path"]).stem: r for r in second["results"]}
        assert fake_ocrmypdf.inputs == [
            b"%PDF-1.4 locked",
            b"%PDF-1.4 scan",
            b"%PDF-1.4 locked",
        ]
        assert records["locked"]["metadata"]["title"] == "locked ocr"
        assert records["locked"]["tei_path"].endswith(".fulltext-ocrmypdf.tei.xml")
        assert records["scan"]["source"] == "cache"
        # The saved articles now come from OCR'd PDFs: one file per PDF.
        titles = sorted(
            ElementTree.parse(path).findtext(".//{*}article-title", default="")
            for path in out.glob("*/*.xml")
            if path.parent.name in {"valid", "incomplete"}
        )
        assert titles == ["locked ocr", "scan ocr"]

    @pytest.mark.usefixtures("no_rate_limit")
    def test_file_that_never_ocrs_is_sent_to_grobid_once(
        self, tmp_path, requests_mock, fake_ocrmypdf
    ) -> None:
        pdf_dir = self._pdfs(tmp_path, ["locked"])
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 locked"] = [8, 8, 8]
        requests_mock.post(self.URL, text=self._tei)
        for _ in range(3):
            result = process_pdf_batch(pdf_dir, tmp_path / "out", ocr=True)
            [record] = result["results"]
            assert record["notes"][0].startswith("ocr_failed:")
            assert record["metadata"]["title"] == "locked plain"
        assert len(fake_ocrmypdf.inputs) == 3
        assert requests_mock.call_count == 1

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("owner", ["pmc", "pdf"])
    def test_rerun_removes_the_earlier_article_a_fresh_run_lacks(
        self, tmp_path, requests_mock, fake_ocrmypdf, owner
    ) -> None:
        """A rerun removes, and reports, the article a fresh run wouldn't save.

        The fallback extraction of the scan has no DOI; the OCR'd one has a
        DOI that a PMC article, or another PDF, already owns (issue #64).
        """

        def tei(request, context) -> str:
            body = request.body.decode("latin-1")
            name = body.split("%PDF-1.4 ")[1].split()[0]
            ocrd = "OCR:%PDF-1.4" in body
            doi = (
                ""
                if name == "scan" and not ocrd
                else '<idno type="DOI">10.1234/shared</idno>'
            )
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader>
                <fileDesc><titleStmt><title>{name}</title></titleStmt>
                <sourceDesc>{doi}</sourceDesc></fileDesc></teiHeader></TEI>"""

        requests_mock.post(self.URL, text=tei)
        names = ["digital", "scan"] if owner == "pdf" else ["scan"]
        pdf_dir = self._pdfs(tmp_path, names)

        def workspace(path: Path) -> Workspace:
            ws = Workspace.init(path)
            if owner == "pmc":
                ws.add_file(
                    "<article/>", "10.1234/shared", "pmc", "s", True, "PMC1.xml"
                )
            return ws

        def corpus(path: Path) -> tuple[list[str], dict[str, int]]:
            files = sorted(
                p.relative_to(path).as_posix()
                for p in path.glob("*/*.xml")
                if p.parent.name in {"valid", "incomplete"}
            )
            stats = Workspace.load(path).manifest.statistics
            counts = {
                k: stats[k] for k in ("total_valid", "total_incomplete", "unique_dois")
            }
            return files, counts

        rerun = tmp_path / "rerun"
        ws = workspace(rerun)
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 scan"] = [7]
        first = process_pdf_batch(pdf_dir, rerun, ws, ocr=True)
        assert first["results"][-1]["notes"][0].startswith("ocr_failed:")
        earlier = {
            Path(first["results"][-1]["jats_path"]).relative_to(rerun).as_posix()
        }
        second = process_pdf_batch(pdf_dir, rerun, ws, ocr=True)
        scan = second["results"][-1]
        assert "duplicate_doi_skipped" in scan["notes"]
        assert [
            n for n in scan["notes"] if n.startswith("removed_earlier_article:")
        ] == [f"removed_earlier_article:{name}" for name in earlier]
        # The owner's article is never touched.
        others = [r for r in second["results"] if r is not scan]
        assert not any(
            n.startswith(("removed_earlier_article:", "kept_earlier_article:"))
            for r in others
            for n in r["notes"]
        )

        clean = tmp_path / "clean"
        fresh = process_pdf_batch(pdf_dir, clean, workspace(clean), ocr=True)
        assert corpus(rerun) == corpus(clean)
        # A rerun counts an unchanged PDF as a duplicate of its own article.
        assert (second["valid"], second["duplicates_skipped"]) == (
            fresh["valid"] - len(names) + 1,
            fresh["duplicates_skipped"] + len(names) - 1,
        )

    @pytest.mark.usefixtures("no_rate_limit")
    def test_earlier_ocr_mode_cache_is_not_ocr_output(
        self, tmp_path, requests_mock, fake_ocrmypdf
    ) -> None:
        """TEI that earlier versions cached as `fulltext-ocr` had no OCR."""
        pdf_dir = self._pdfs(tmp_path, ["scan"])
        out = tmp_path / "out"
        cache = out / "tei_cache"
        cache.mkdir(parents=True)
        sha1 = sha1_of_file(str(pdf_dir / "scan.pdf"))
        stale = cache / f"{sha1}.fulltext-ocr.tei.xml"
        stale.write_text(
            """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>
            <titleStmt><title>scan plain</title></titleStmt>
            </fileDesc></teiHeader></TEI>""",
            encoding="utf-8",
        )
        requests_mock.post(self.URL, text=self._tei)
        result = process_pdf_batch(pdf_dir, out, ocr=True)
        [record] = result["results"]
        assert record["metadata"]["title"] == "scan ocr"
        assert fake_ocrmypdf.inputs == [b"%PDF-1.4 scan"]
        assert record["tei_path"].endswith(".fulltext-ocrmypdf.tei.xml")

    @pytest.mark.parametrize("given", ["fulltext-ocr", "fulltext"])
    def test_legacy_tei_claimed_under_an_ocr_mode_is_reused_offline(
        self, tmp_path, requests_mock, sample_tei_xml, given
    ) -> None:
        """Earlier versions claimed old TEI for `fulltext-ocr`; it is plain."""
        pdf_dir = self._pdfs(tmp_path, ["scan"])
        out = tmp_path / "out"
        cache = out / "tei_cache"
        cache.mkdir(parents=True)
        sha1 = sha1_of_file(str(pdf_dir / "scan.pdf"))
        legacy = cache / f"scan.{sha1[:8]}.tei.xml"
        legacy.write_text(sample_tei_xml, encoding="utf-8")
        assert owns_legacy_pdf_name(cache, legacy.name, f"tei:{sha1}:fulltext-ocr")
        result = process_pdf_batch(pdf_dir, out, legacy_tei_mode=given)
        [record] = result["results"]
        assert record["source"] == "cache"
        assert record["metadata"]["title"] == "Sample Paper Title"
        assert requests_mock.call_count == 0

    @pytest.mark.usefixtures("no_rate_limit")
    def test_legacy_ocr_mode_is_read_as_a_plain_extraction(
        self, tmp_path, requests_mock, fake_ocrmypdf, sample_tei_xml
    ) -> None:
        """Old `--ocr` runs never did OCR, so their TEI is plain full text."""
        pdf_dir = self._pdfs(tmp_path, ["scan"])
        out = tmp_path / "out"
        cache = out / "tei_cache"
        cache.mkdir(parents=True)
        sha1 = sha1_of_file(str(pdf_dir / "scan.pdf"))
        (cache / f"scan.{sha1[:8]}.tei.xml").write_text(
            sample_tei_xml, encoding="utf-8"
        )
        requests_mock.post(self.URL, text=self._tei)

        ocr_run = process_pdf_batch(
            pdf_dir, out, ocr=True, legacy_tei_mode="fulltext-ocr"
        )
        assert ocr_run["results"][0]["metadata"]["title"] == "scan ocr"
        assert fake_ocrmypdf.inputs == [b"%PDF-1.4 scan"]

        plain = process_pdf_batch(pdf_dir, out, legacy_tei_mode="fulltext-ocr")
        assert plain["results"][0]["source"] == "cache"
        assert plain["results"][0]["metadata"]["title"] == "Sample Paper Title"
        assert requests_mock.call_count == 1

    @pytest.mark.parametrize(
        "spelling", ["Scan.1234abcd.jats.xml", "scan.1234abcd.jats.xml"]
    )
    def test_the_dois_own_article_is_never_removed(self, tmp_path, spelling) -> None:
        """A PDF renamed only in case still owns its article (case-insensitive volumes)."""
        ws = Workspace.init(tmp_path)
        owner = ws.add_file(
            "<a/>", "10.1/d", "pdf", "s", True, "Scan.1234abcd.jats.xml", pdf_sha1="abc"
        )
        assert ws.earlier_pdf_articles("10.1/d", spelling) == []
        assert ws.remove_earlier_pdf_articles("10.1/d", spelling, owner) == []
        assert owner.read_text() == "<a/>"
        assert _indexed_file(ws, "10.1/d") == "valid/Scan.1234abcd.jats.xml"

    def test_missing_ocrmypdf_stops_before_any_work(
        self, tmp_path, requests_mock, monkeypatch
    ) -> None:
        monkeypatch.setattr("text_fetch.ocr.find_ocrmypdf", lambda: None)
        pdf_dir = self._pdfs(tmp_path, ["scan"])
        out = tmp_path / "out"
        with pytest.raises(OCRUnavailableError, match="OCRmyPDF"):
            process_pdf_batch(pdf_dir, out, ocr=True)
        assert not out.exists()
        assert requests_mock.call_count == 0

    def test_ocrmypdf_setup_failure_stops_the_batch(
        self, tmp_path, requests_mock, fake_ocrmypdf
    ) -> None:
        """A missing Tesseract would fail every file, so stop at the first."""
        pdf_dir = self._pdfs(tmp_path, ["a", "b"])
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 a"] = [3]
        with pytest.raises(OCRUnavailableError, match="code 3"):
            process_pdf_batch(pdf_dir, tmp_path / "out", ocr=True)
        assert fake_ocrmypdf.inputs == [b"%PDF-1.4 a"]
        assert requests_mock.call_count == 0


type _FirstRun = dict[str, str | None | tuple[str, bool]]
type _Rerun = dict[str, str]


class TestEarlierExtractions:
    """A rerun removes what a fresh run wouldn't save (issue #64).

    A PDF's new extraction can have a DOI that another article owns. What
    its earlier extraction saved is then stale. It is removed once the
    DOI's owner is settled: an article not saved from a PDF, or a PDF's
    article that this run saved or found unchanged. Otherwise it is kept
    and reported.
    """

    URL = "http://localhost:8070/api/processFulltextDocument"

    @pytest.fixture
    def grobid(self, requests_mock) -> dict:
        """GROBID finds in PDF `name` the DOI `grobid[name]`, or none, or fails.

        A list gives the DOI of each request in turn, as for identical copies.
        """
        dois: dict = {}

        def tei(request, context) -> str:
            name = request.body.decode("latin-1").split("%PDF-1.4 ")[1].split()[0]
            doi = dois[name]
            if isinstance(doi, list):
                doi = doi.pop(0)
            if doi == "fail":
                context.status_code = 500
                return "GROBID error"
            idno = f'<idno type="DOI">{doi}</idno>' if doi else ""
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader>
                <fileDesc><titleStmt><title>{name} {doi}</title></titleStmt>
                <sourceDesc>{idno}</sourceDesc></fileDesc></teiHeader>
                <text><body><p>Body.</p></body></text></TEI>"""

        requests_mock.post(self.URL, text=tei)
        return dois

    @staticmethod
    def _workspace(path: Path, pmc_doi: str | None) -> Workspace:
        ws = Workspace.init(path)
        if pmc_doi:
            ws.add_file("<article/>", pmc_doi, "pmc", "s", True, "PMC1.xml")
        return ws

    @staticmethod
    def _run(grobid: dict, pdf_dir: Path, ws: Workspace, dois: dict) -> dict:
        pdf_dir.mkdir(exist_ok=True)
        for name in dois:
            (pdf_dir / f"{name}.pdf").write_bytes(f"%PDF-1.4 {name}".encode())
        grobid.clear()
        grobid.update(dois)
        return process_pdf_batch(pdf_dir, ws.path, ws, save_tei=False)

    @staticmethod
    def _corpus(path: Path) -> tuple[dict[str, tuple[str | None, str | None]], dict]:
        """Each article's title and the DOI the index gives it; stored counts."""
        ws = Workspace.load(path)
        owners = {_indexed_file(ws, d): d for d in ws.doi_index}
        files = {}
        for article in path.glob("*/*.xml"):
            if article.parent.name in {"valid", "incomplete"}:
                name = article.relative_to(path).as_posix()
                title = ElementTree.parse(article).findtext(".//{*}article-title")
                files[name] = (title, owners.pop(name, None))
        assert not owners, f"DOI index entries without a file: {owners}"
        stats = ws.manifest.statistics
        counts = {
            k: stats[k] for k in ("total_valid", "total_incomplete", "unique_dois")
        }
        assert counts["total_valid"] == len([f for f in files if f[0] == "v"])
        assert counts["total_incomplete"] == len([f for f in files if f[0] == "i"])
        assert counts["unique_dois"] == len(ws.doi_index)
        return files, counts

    @staticmethod
    def _check_notes(ws: Workspace, result: dict) -> None:
        """Totals add up, and every note about an earlier article is true."""
        assert result["total"] == sum(
            result[k] for k in ("valid", "incomplete", "duplicates_skipped", "errors")
        )
        for r in result["results"]:
            for note in r["notes"]:
                kind, _, name = note.partition(":")
                if kind == "removed_earlier_article":
                    assert not (ws.path / name).exists(), note
                if kind == "kept_earlier_article":
                    assert (ws.path / name).is_file(), note
            if r["jats_path"]:
                assert Path(r["jats_path"]).is_file()

    # pmc_doi, DOIs of the first run, DOIs of the rerun. A PDF before its
    # DOI's owner would get the DOI on a fresh run, but an article that has a
    # DOI keeps it (as for PMC articles), so the fresh run leaves those out.
    CASES: dict[str, tuple[str | None, _FirstRun, _Rerun, set[str]]] = {
        # The issue: a scan saved without a DOI, then read with PMC's DOI.
        "pmc-owns-new-doi": ("10.1/pmc", {"scan": None}, {"scan": "10.1/pmc"}, set()),
        # d, earlier in the input, is saved again before s needs its DOI.
        "pdf-owner-earlier-in-input": (
            None,
            {"d": "10.1/d", "s": None},
            {"d": "10.1/d", "s": "10.1/d"},
            set(),
        ),
        # d comes after a: a's earlier article goes at the end of the batch.
        "pdf-owner-later-in-input": (
            None,
            {"a": None, "d": "10.1/d"},
            {"a": "10.1/d", "d": "10.1/d"},
            {"a"},
        ),
        "two-earlier-articles-one-owner": (
            None,
            {"a": None, "b": None, "d": "10.1/d"},
            {"a": "10.1/d", "b": "10.1/d", "d": "10.1/d"},
            {"a", "b"},
        ),
        # Removing a's earlier article frees b's DOI, later in the input.
        "removal-frees-doi": (
            "10.1/pmc",
            {"a": "10.1/b"},
            {"a": "10.1/pmc", "b": "10.1/b"},
            set(),
        ),
        # The owner's article moves from incomplete/ to valid/.
        "owner-changes-class": (
            None,
            {"a": None, "d": ("10.1/d", False)},
            {"a": "10.1/d", "d": "10.1/d"},
            {"a"},
        ),
    }

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("case", CASES)
    def test_rerun_matches_a_fresh_run(self, tmp_path, grobid, case) -> None:
        pmc_doi, before, after, left_out = self.CASES[case]
        rerun_ws = self._workspace(tmp_path / "rerun", pmc_doi)
        with self._incomplete(before):
            first = self._run(grobid, tmp_path / "pdfs", rerun_ws, self._dois(before))
        assert first["errors"] == 0
        assert first["incomplete"] == sum(
            isinstance(v, tuple) and not v[1] for v in before.values()
        )
        rerun = self._run(grobid, tmp_path / "pdfs", rerun_ws, after)

        fresh_ws = self._workspace(tmp_path / "fresh", pmc_doi)
        fresh_after = {k: v for k, v in after.items() if k not in left_out}
        fresh = self._run(grobid, tmp_path / "fresh-pdfs", fresh_ws, fresh_after)

        assert self._corpus(rerun_ws.path) == self._corpus(fresh_ws.path)
        assert rerun["errors"] == 0
        self._check_notes(rerun_ws, rerun)
        notes = [n for r in rerun["results"] for n in r["notes"]]
        assert any(n.startswith("removed_earlier_article:") for n in notes)
        assert not any(n.startswith("kept_earlier_article:") for n in notes)
        # Results stay in input order.
        assert [Path(r["pdf_path"]).stem for r in rerun["results"]] == sorted(after)
        assert fresh["errors"] == 0

    @staticmethod
    def _dois(spec: dict) -> dict:
        return {k: v[0] if isinstance(v, tuple) else v for k, v in spec.items()}

    @staticmethod
    def _incomplete(spec: dict):
        """Save the PDFs whose spec is (doi, False) as incomplete articles."""
        names = {k for k, v in spec.items() if isinstance(v, tuple) and not v[1]}
        real = JATSValidator.validate

        def validate(self, jats_xml):
            report = real(self, jats_xml)
            # The stylesheet writes namespaced JATS: <j:article-title>.
            if any(f"article-title>{n} " in jats_xml for n in names):
                report.status = ValidationStatus.INCOMPLETE
            return report

        return patch.object(JATSValidator, "validate", validate)

    # PDFs whose DOI another PDF's earlier article holds (#71): pdf DOIs of the
    # first run and of the rerun. On main the paper was missing until a later
    # run, or the DOIs stayed swapped for good.
    HELD_BY_ANOTHER_PDF: dict[str, tuple[_FirstRun, _Rerun]] = {
        "new-pdf-freed-later": ({"x": "10.1/a"}, {"a": "10.1/a", "x": "10.1/x"}),
        "owner-freed-later": (
            {"a": None, "x": "10.1/a"},
            {"a": "10.1/a", "x": "10.1/x"},
        ),
        "chain": (
            {"a": None, "b": "10.1/b", "x": "10.1/a"},
            {"a": "10.1/a", "b": "10.1/b", "x": "10.1/b"},
        ),
        "swap": ({"a": "10.1/x", "x": "10.1/a"}, {"a": "10.1/a", "x": "10.1/x"}),
        "swap-and-class-change": (
            {"a": ("10.1/x", False), "x": "10.1/a"},
            {"a": "10.1/a", "x": "10.1/x"},
        ),
        "three-way": (
            {"a": "10.1/b", "b": "10.1/c", "c": "10.1/a"},
            {"a": "10.1/a", "b": "10.1/b", "c": "10.1/c"},
        ),
        # Every rerun on main skipped all five, and 10.1/q stayed indexed to
        # e's article, another paper.
        "swap-and-chain": (
            {"a": "10.1/p", "c": "10.1/r", "e": "10.1/q"},
            {"a": "10.1/r", "b": "10.1/q", "c": "10.1/p", "d": "10.1/q", "e": "10.1/p"},
        ),
    }

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("case", HELD_BY_ANOTHER_PDF)
    def test_rerun_settles_dois_held_by_other_pdfs_like_a_fresh_run(
        self, tmp_path, grobid, requests_mock, case
    ) -> None:
        """One rerun gives each DOI to the first PDF claiming it, as a fresh
        run does, sends each PDF to GROBID once, and a second rerun changes
        nothing (#71)."""
        before, after = self.HELD_BY_ANOTHER_PDF[case]
        ws = self._workspace(tmp_path / "ws", None)
        with self._incomplete(before):
            assert (
                self._run(grobid, tmp_path / "pdfs", ws, self._dois(before))["errors"]
                == 0
            )
        calls = requests_mock.call_count
        result = self._run(grobid, tmp_path / "pdfs", ws, after)
        assert requests_mock.call_count - calls == len(after)
        assert result["errors"] == 0
        self._check_notes(ws, result)
        assert not any(
            n.startswith("kept_earlier_article:")
            for r in result["results"]
            for n in r["notes"]
        )
        assert [Path(r["pdf_path"]).stem for r in result["results"]] == sorted(after)

        fresh = self._workspace(tmp_path / "fresh", None)
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, after)
        settled = self._corpus(ws.path)
        assert settled == self._corpus(fresh.path)
        again = self._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), after)
        assert self._corpus(ws.path) == settled
        assert again["valid"] == again["incomplete"] == again["errors"] == 0

    @pytest.mark.usefixtures("no_rate_limit")
    def test_failing_pdf_keeps_the_doi_its_article_holds(
        self, tmp_path, grobid
    ) -> None:
        """x fails at GROBID, so its earlier article keeps 10.1/a, and a, which
        now claims 10.1/a, keeps its earlier article and reports it; c and d,
        whose DOIs are swapped, are settled in the same run. Once x is
        extracted again, a is settled too (#71)."""
        before = {"a": "10.1/x", "c": "10.1/d", "d": "10.1/c", "x": "10.1/a"}
        after = {"a": "10.1/a", "c": "10.1/c", "d": "10.1/d", "x": "10.1/x"}
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, before)
        a_article = _owner_file(ws, "10.1/x")
        x_article = _owner_file(ws, "10.1/a")

        result = self._run(grobid, tmp_path / "pdfs", ws, after | {"x": "fail"})
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert result["errors"] == 1
        assert "grobid_processing_failed" in records["x"]["notes"]
        name = a_article.relative_to(ws.path).as_posix()
        assert records["a"]["notes"] == [
            f"kept_earlier_article:{name}",
            "duplicate_doi_skipped",
        ]
        ws = Workspace.load(ws.path)
        assert ws.doi_owner_file("10.1/a") == x_article
        assert ws.doi_owner_file("10.1/x") == a_article
        assert "c 10.1/c" in _owner_file(ws, "10.1/c").read_text()
        assert "d 10.1/d" in _owner_file(ws, "10.1/d").read_text()
        self._check_notes(ws, result)
        self._corpus(ws.path)

        self._run(grobid, tmp_path / "pdfs", ws, after)
        fresh = self._workspace(tmp_path / "fresh", None)
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, after)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("case", ["swap", "swap-and-chain"])
    def test_rerun_stopped_after_any_change_converges(
        self, tmp_path, grobid, case
    ) -> None:
        """A rerun stopped after each of its article changes in turn leaves a
        workspace that opens, matches its files, and indexes every DOI a
        saved article claims; the next rerun matches a fresh run (#71)."""
        before, after = self.HELD_BY_ANOTHER_PDF[case]
        fresh = self._workspace(tmp_path / "fresh", None)
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, after)
        expected = self._corpus(fresh.path)
        real = Workspace._finish_publication
        stops = 0
        while True:
            ws = self._workspace(tmp_path / f"ws{stops}", None)
            self._run(grobid, tmp_path / "pdfs", ws, before)
            changes = 0

            def stop_after(self, *args, limit=stops + 1):
                nonlocal changes
                real(self, *args)
                changes += 1
                if changes == limit:
                    raise KeyboardInterrupt

            try:
                with patch.object(Workspace, "_finish_publication", stop_after):
                    self._run(grobid, tmp_path / "pdfs", ws, after)
            except KeyboardInterrupt:
                stopped = True
            else:
                stopped = False
            files, _ = self._corpus(ws.path)
            # Each DOI a fresh run gives a PDF is indexed while any article
            # holds that PDF's paper, so a fetch from another source can't
            # save the paper twice.
            stopped_ws = Workspace.load(ws.path)
            papers = set()
            for title, _ in files.values():
                assert title
                papers.add(title.split()[0])
            for title, doi in expected[0].values():
                assert title
                if doi and title.split()[0] in papers:
                    assert stopped_ws.has_doi(doi), (stops, doi, files)
            self._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), after)
            assert self._corpus(ws.path) == expected, stops
            if not stopped:
                break
            stops += 1
        assert stops >= 2

    @pytest.mark.usefixtures("no_rate_limit")
    def test_rerun_gives_back_a_doi_indexed_to_another_pdfs_article(
        self, tmp_path, grobid
    ) -> None:
        """The index gives a's DOI to b's article while a's article, unchanged,
        holds the paper. The rerun indexes the DOI to a's article again, as a
        fresh run would; main removed a's article as a duplicate (#71)."""
        dois = {"a": "10.1/a", "b": "10.1/b"}
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, dois)
        b_article = _owner_file(ws, "10.1/b").relative_to(ws.path).as_posix()
        ws.doi_index.add("10.1/a", b_article, "pdf", "s")

        result = self._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), dois)
        assert result["errors"] == 0
        self._check_notes(ws, result)
        fresh = self._workspace(tmp_path / "fresh", None)
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, dois)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize(
        "after",
        [
            pytest.param({"a": "10.1/r", "b": "10.1/q"}, id="doi-moves-to-b"),
            pytest.param(
                {"a": "10.1/q", "b": ("10.1/r", False)},
                id="b-incomplete",
            ),
        ],
    )
    def test_rerun_settles_a_respelled_article_like_a_fresh_run(
        self, tmp_path, grobid, after
    ) -> None:
        """b's article is spelled otherwise on disk (a case-insensitive
        volume). The rerun settles b as a fresh run does (#71).
        doi-moves-to-b: re-pointing a's DOI to b's article under its on-disk
        spelling made b's own DOI look like another article's, and b was
        skipped on every rerun; control on main. b-incomplete: b's new
        extraction is incomplete, after a run that saved b into its respelled
        file; main kept the article in valid/ for good, since the index then
        named it by its on-disk spelling and b's DOI looked like another
        article's."""
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, {"a": "10.1/q", "b": "10.1/s"})
        b_article = _owner_file(ws, "10.1/s")
        upper = b_article.with_name(
            b_article.name.removesuffix(".jats.xml").upper() + ".jats.xml"
        )
        b_article.rename(upper)
        if not b_article.exists():
            pytest.skip("case-sensitive volume")

        def corpus(path: Path) -> dict[str, tuple[str | None, str | None]]:
            loaded = Workspace.load(path)
            owners = {_indexed_file(loaded, d).casefold(): d for d in loaded.doi_index}
            return {
                a.relative_to(path).as_posix().casefold(): (
                    ElementTree.parse(a).findtext(".//{*}article-title"),
                    owners.get(a.relative_to(path).as_posix().casefold()),
                )
                for a in path.glob("*/*.xml")
            }

        if after["a"] == "10.1/q":
            # Save b into its respelled file, which the index then names.
            between = {"a": "10.1/q", "b": "10.1/r"}
            self._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), between)
        fresh = self._workspace(tmp_path / "fresh", None)
        with self._incomplete(after):
            self._run(grobid, tmp_path / "fresh-pdfs", fresh, self._dois(after))
            for _ in range(2):
                result = self._run(
                    grobid,
                    tmp_path / "pdfs",
                    Workspace.load(ws.path),
                    self._dois(after),
                )
                assert result["errors"] == 0
                assert corpus(ws.path) == corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    def test_doi_another_process_saves_during_the_run_makes_a_duplicate(
        self, tmp_path, grobid
    ) -> None:
        """a's new DOI is held by x's earlier article, so the run plans to give
        it to a; before a is saved, another process gives the DOI to a PMC
        article. a is then a duplicate of it, and its earlier article goes, as
        in a fresh run (#71)."""
        before = {"a": None, "x": "10.1/d"}
        after = {"a": "10.1/d", "x": "10.1/x"}
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, before)
        x_article = ws.doi_owner_file("10.1/d")
        (a_article,) = (p for p in ws.valid_dir.glob("*.xml") if p != x_article)
        real = Workspace.plan_pdf_batch

        def plan_then_change(self, *args):
            plan = real(self, *args)
            other = Workspace.load(self.path)
            assert other.doi_index.remove("10.1/d")
            other.add_file("<article/>", "10.1/d", "pmc", "s", True, "PMC1.xml")
            return plan

        with patch.object(Workspace, "plan_pdf_batch", plan_then_change):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        name = a_article.relative_to(ws.path).as_posix()
        assert records["a"]["notes"] == [
            f"removed_earlier_article:{name}",
            "duplicate_doi_skipped",
        ]
        self._check_notes(ws, result)
        fresh = self._workspace(tmp_path / "fresh", "10.1/d")
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, after)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    def test_refused_save_keeps_its_papers_doi_indexed(self, tmp_path, grobid) -> None:
        """k's new DOI is held by i's earlier article, which goes because i's
        new DOI is PMC's. Saving k is refused, so the DOI moves to k's earlier
        article, which holds the same paper, instead of being dropped (#71)."""
        before = {"i": "10.1/k", "k": None}
        after = {"i": "10.1/pmc", "k": "10.1/k"}
        ws = self._workspace(tmp_path / "ws", "10.1/pmc")
        self._run(grobid, tmp_path / "pdfs", ws, before)
        i_article = _owner_file(ws, "10.1/k")
        (k_article,) = (p for p in ws.valid_dir.glob("*.jats.xml") if p != i_article)
        real = Workspace.add_file

        def refuse_k(self, *args, **kwargs):
            if ">k 10.1/k</" in kwargs["jats_content"]:
                raise PermissionError("locked")
            return real(self, *args, **kwargs)

        with patch.object(Workspace, "add_file", refuse_k):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
        assert result["errors"] == 1
        assert not i_article.exists()
        ws = Workspace.load(ws.path)
        assert ws.doi_owner_file("10.1/k") == k_article
        self._check_notes(ws, result)
        self._corpus(ws.path)

        self._run(grobid, tmp_path / "pdfs", ws, after)
        fresh = self._workspace(tmp_path / "fresh", "10.1/pmc")
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, after)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    def test_stop_during_extraction_changes_nothing(self, tmp_path, grobid) -> None:
        """Nothing is saved until every PDF is extracted, so a stop while
        extracting leaves the workspace as it was (#71). Main had already
        saved a's new extraction."""
        before = {"a": "10.1/a", "x": "10.1/x"}
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, before)
        snapshot = self._corpus(ws.path)
        metadata = {
            p.name: p.read_bytes() for p in ws.meta_dir.iterdir() if p.is_file()
        }
        real = GROBIDClient.process_pdf
        seen = []

        def stop_at_second(self, *args, **kwargs):
            seen.append(args)
            if len(seen) == 2:
                raise KeyboardInterrupt
            return real(self, *args, **kwargs)

        with (
            patch.object(GROBIDClient, "process_pdf", stop_at_second),
            pytest.raises(KeyboardInterrupt),
        ):
            self._run(grobid, tmp_path / "pdfs", ws, {"a": "10.1/new", "x": "10.1/x"})
        assert self._corpus(ws.path) == snapshot
        assert {
            p.name: p.read_bytes() for p in ws.meta_dir.iterdir() if p.is_file()
        } == metadata
        assert not list(ws.meta_dir.glob("pdf-batch-*"))

    @pytest.mark.usefixtures("no_rate_limit")
    def test_earlier_article_is_kept_while_its_dois_owner_is_missing(
        self, tmp_path, grobid, caplog
    ) -> None:
        """Without the owner's file, removing the PDF's article could lose the paper."""
        ws = self._workspace(tmp_path / "ws", "10.1/pmc")
        first = self._run(grobid, tmp_path / "pdfs", ws, {"scan": None})
        earlier = Path(first["results"][0]["jats_path"])
        (ws.valid_dir / "PMC1.xml").unlink()

        result = self._run(grobid, tmp_path / "pdfs", ws, {"scan": "10.1/pmc"})
        name = earlier.relative_to(ws.path).as_posix()
        assert result["results"][0]["notes"] == [
            f"kept_earlier_article:{name}",
            "duplicate_doi_skipped",
        ]
        assert earlier.is_file()
        assert "valid/PMC1.xml, is missing" in caplog.text

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize(
        "why", ["owner-pdf-failed", "owner-kept", "owner-elsewhere"]
    )
    def test_earlier_article_is_kept_while_its_dois_owner_is_unconfirmed(
        self, tmp_path, grobid, caplog, why
    ) -> None:
        """x's stale article owns a's new DOI, and this run can't settle it.

        x failed at GROBID, x's own earlier article was kept, or x is in
        another folder. Removing a's article would leave x's text as the
        only article under a's DOI. A later run that settles x saves a.
        """
        pmc = "10.1/x" if why == "owner-kept" else None
        ws = self._workspace(tmp_path / "ws", pmc)
        pdfs = tmp_path / "pdfs"
        x_dir = tmp_path / "other" if why == "owner-elsewhere" else pdfs
        first = self._run(grobid, pdfs, ws, {"a": None})
        self._run(grobid, x_dir, ws, {"x": "10.1/a"})
        a_article = Path(first["results"][0]["jats_path"])
        name = a_article.relative_to(ws.path).as_posix()
        if why == "owner-kept":
            (ws.valid_dir / "PMC1.xml").rename(tmp_path / "PMC1.xml")

        x_now = "fail" if why == "owner-pdf-failed" else "10.1/x"
        rerun = {"a": "10.1/a"} | ({} if why == "owner-elsewhere" else {"x": x_now})
        result = self._run(grobid, pdfs, ws, rerun)
        a = next(r for r in result["results"] if Path(r["pdf_path"]).stem == "a")
        assert a["notes"] == [f"kept_earlier_article:{name}", "duplicate_doi_skipped"]
        assert a_article.read_text(encoding="utf-8")
        assert "didn't confirm as current" in caplog.text
        assert not any(
            n.startswith("removed_earlier_article:")
            for r in result["results"]
            for n in r["notes"]
        )

        # Once x is settled, a gets its DOI.
        if why == "owner-kept":
            (tmp_path / "PMC1.xml").rename(ws.valid_dir / "PMC1.xml")
        self._run(grobid, x_dir, ws, {"x": "10.1/x"})
        self._run(grobid, pdfs, ws, {"a": "10.1/a"})
        assert ws.doi_owner_file("10.1/a") == a_article

    @pytest.mark.usefixtures("no_rate_limit")
    def test_owner_changed_by_another_run_keeps_the_earlier_article(
        self, tmp_path, grobid, caplog
    ) -> None:
        """Another run frees the DOI between this run's check and its removal."""
        ws = self._workspace(tmp_path / "ws", "10.1/pmc")
        first = self._run(grobid, tmp_path / "pdfs", ws, {"scan": None})
        earlier = Path(first["results"][0]["jats_path"])
        real = Workspace.remove_earlier_pdf_articles

        def replaced_meanwhile(self, *args):
            Workspace.load(self.path).add_file(
                "<new/>", "10.1/new", "pmc", "s", True, "PMC1.xml"
            )
            return real(self, *args)

        with patch.object(Workspace, "remove_earlier_pdf_articles", replaced_meanwhile):
            result = self._run(grobid, tmp_path / "pdfs", ws, {"scan": "10.1/pmc"})
        assert earlier.is_file()
        assert result["results"][0]["notes"][0].startswith("kept_earlier_article:")
        assert "no article owns it now" in caplog.text

    # Where the removal happens: (pmc_doi, first run, rerun, PDF removing).
    WHERE: dict[str, tuple[str | None, _FirstRun, _Rerun, str]] = {
        "in-the-loop": ("10.1/pmc", {"scan": None}, {"scan": "10.1/pmc"}, "scan"),
        "at-the-end": (
            None,
            {"a": None, "d": "10.1/d"},
            {"a": "10.1/d", "d": "10.1/d"},
            "a",
        ),
    }

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("where", WHERE)
    @pytest.mark.parametrize("fails", ["before-removing", "after-removing"])
    def test_pdf_whose_removal_fails_is_an_error_and_the_batch_finishes(
        self, tmp_path, grobid, where, fails
    ) -> None:
        pmc_doi, before, after, name = self.WHERE[where]
        ws = self._workspace(tmp_path / "ws", pmc_doi)
        first = self._run(grobid, tmp_path / "pdfs", ws, before)
        earlier = next(
            Path(r["jats_path"])
            for r in first["results"]
            if Path(r["pdf_path"]).stem == name
        )
        real = Workspace.remove_earlier_pdf_articles

        def fail(self, *args):
            if fails == "after-removing":
                real(self, *args)
            raise OSError("read-only")

        with patch.object(Workspace, "remove_earlier_pdf_articles", fail):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert list(records) == sorted(after)
        assert result["errors"] == 1
        # A removal made before the failure is reported.
        removed = earlier.relative_to(ws.path).as_posix()
        assert records[name]["notes"] == ["processing_error:read-only"] + (
            [f"removed_earlier_article:{removed}"] if fails == "after-removing" else []
        )
        assert earlier.exists() == (fails == "before-removing")
        self._check_notes(ws, result)
        self._corpus(ws.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("where", WHERE)
    def test_pdf_failing_after_its_removal_reports_the_removal(
        self, tmp_path, grobid, where
    ) -> None:
        """Recording the duplicate fails after the earlier article is gone: the
        PDF is an error, and its notes and the summary still name the removal."""
        pmc_doi, before, after, name = self.WHERE[where]
        ws = self._workspace(tmp_path / "ws", pmc_doi)
        first = self._run(grobid, tmp_path / "pdfs", ws, before)
        earlier = next(
            Path(r["jats_path"])
            for r in first["results"]
            if Path(r["pdf_path"]).stem == name
        )
        removed = earlier.relative_to(ws.path).as_posix()

        def disk_full(self, doi):
            raise OSError(28, "No space left on device")

        with patch.object(Workspace, "record_duplicate_skip", disk_full):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert result["errors"] == 1
        assert records[name]["notes"][0].startswith("processing_error:")
        assert records[name]["notes"][1:] == [f"removed_earlier_article:{removed}"]
        assert not earlier.exists()
        self._check_notes(ws, result)
        self._corpus(ws.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("where", WHERE)
    def test_undeletable_earlier_article_is_kept_and_the_batch_finishes(
        self, tmp_path, grobid, where
    ) -> None:
        """The earlier article can't be deleted (a locked file): the PDF is an
        error, the article stays, later PDFs are saved, the workspace opens,
        and a run once it can be deleted removes it."""
        pmc_doi, before, after, name = self.WHERE[where]
        ws = self._workspace(tmp_path / "ws", pmc_doi)
        first = self._run(grobid, tmp_path / "pdfs", ws, before)
        earlier = next(
            Path(r["jats_path"])
            for r in first["results"]
            if Path(r["pdf_path"]).stem == name
        )
        unlink = Path.unlink

        def locked(self, missing_ok=False):
            if self == earlier:
                raise PermissionError(1, "Operation not permitted", str(self))
            return unlink(self, missing_ok=missing_ok)

        after = after | {"z": "10.1/z"}
        with patch.object(Path, "unlink", locked):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
            records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
            assert result["errors"] == 1
            assert records[name]["notes"] == [
                f"processing_error:[Errno 1] Operation not permitted: {str(earlier)!r}"
            ]
            assert records["z"]["jats_path"]
            assert earlier.is_file()
            self._check_notes(ws, result)
            self._corpus(ws.path)
            assert Workspace.load(ws.path).doi_owner_file("10.1/z")

        self._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), after)
        assert not earlier.exists()
        fresh = self._workspace(tmp_path / "fresh", pmc_doi)
        owners = {k: v for k, v in after.items() if k != name}
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, owners)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("where", WHERE)
    def test_disk_error_while_journaling_a_removal_leaves_a_consistent_workspace(
        self, tmp_path, grobid, where
    ) -> None:
        """The removal's journal can't be written: the PDF is an error, and the
        workspace on disk still matches its files. A later run removes it."""
        pmc_doi, before, after, name = self.WHERE[where]
        ws = self._workspace(tmp_path / "ws", pmc_doi)
        self._run(grobid, tmp_path / "pdfs", ws, before)
        real = workspace_module._write_json_atomically

        def disk_full(path, data):
            if path.name == "publishing-article.json" and data.get("removed"):
                raise OSError(28, "No space left on device")
            return real(path, data)

        with patch.object(workspace_module, "_write_json_atomically", disk_full):
            result = self._run(grobid, tmp_path / "pdfs", ws, after)
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert result["errors"] == 1
        assert records[name]["notes"][0].startswith("processing_error:")
        self._check_notes(ws, result)
        self._corpus(ws.path)

        reopened = Workspace.load(ws.path)
        self._run(grobid, tmp_path / "pdfs", reopened, after)
        fresh = self._workspace(tmp_path / "fresh", pmc_doi)
        owners = {k: v for k, v in after.items() if k != name}
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, owners)
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("where", WHERE)
    def test_earlier_article_linked_out_of_its_folder_is_an_error(
        self, tmp_path, grobid, where
    ) -> None:
        """The removal is refused before it is journaled, so the workspace opens."""
        pmc_doi, before, after, name = self.WHERE[where]
        ws = self._workspace(tmp_path / "ws", pmc_doi)
        first = self._run(grobid, tmp_path / "pdfs", ws, before)
        article = next(
            Path(r["jats_path"])
            for r in first["results"]
            if Path(r["pdf_path"]).stem == name
        )
        elsewhere = tmp_path / "elsewhere.xml"
        article.rename(elsewhere)
        try:
            article.symlink_to(elsewhere)
        except OSError:
            pytest.skip("symbolic links aren't available")

        result = self._run(grobid, tmp_path / "pdfs", ws, after)
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert result["errors"] == 1
        (note,) = records[name]["notes"]
        assert note.startswith("processing_error:Article path leaves the workspace")
        assert article.is_symlink() and elsewhere.is_file()
        assert not list(ws.meta_dir.glob("publishing-article.json"))
        reopened = Workspace.load(ws.path)
        assert self._run(grobid, tmp_path / "pdfs", reopened, after)["errors"] == 1

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize("order", ["doi-copy-first", "no-doi-copy-first"])
    def test_identical_copies_with_different_extractions(
        self, tmp_path, grobid, order
    ) -> None:
        """Copies share one article: neither removes what this run saved.

        Control: main removes nothing, so this guards the removal.

        GROBID (or OCR) gives one copy PMC's DOI and the other none. A fresh
        run saves the copy without a DOI; so does the rerun, and its notes
        name no article as removed that exists.
        """
        ws = self._workspace(tmp_path / "ws", "10.1/pmc")
        pdfs = tmp_path / "pdfs"
        self._run(grobid, pdfs, ws, {"s": None})
        (pdfs / "s~copy.pdf").write_bytes(b"%PDF-1.4 s")
        dois = ["10.1/pmc", None] if order == "doi-copy-first" else [None, "10.1/pmc"]
        result = self._run(grobid, pdfs, ws, {"s": dois})
        self._check_notes(ws, result)
        # The copies' article holds this run's extraction: it isn't stale.
        assert not any(
            n.startswith("kept_earlier_article:")
            for r in result["results"]
            for n in r["notes"]
        )

        fresh = self._workspace(tmp_path / "fresh", "10.1/pmc")
        fresh_pdfs = tmp_path / "fresh-pdfs"
        fresh_pdfs.mkdir()
        (fresh_pdfs / "s~copy.pdf").write_bytes(b"%PDF-1.4 s")
        dois = ["10.1/pmc", None] if order == "doi-copy-first" else [None, "10.1/pmc"]
        self._run(grobid, fresh_pdfs, fresh, {"s": dois})
        assert self._corpus(ws.path) == self._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    def test_interrupted_end_of_batch_then_rerun_matches_a_fresh_run(
        self, tmp_path, grobid
    ) -> None:
        """Stopped right after the first of two removals at the end of the batch."""
        _, before, after, left_out = self.CASES["two-earlier-articles-one-owner"]
        ws = self._workspace(tmp_path / "ws", None)
        self._run(grobid, tmp_path / "pdfs", ws, before)
        real = Workspace.remove_earlier_pdf_articles

        def stop_after_removing(self, *args):
            real(self, *args)
            raise KeyboardInterrupt

        with (
            patch.object(Workspace, "remove_earlier_pdf_articles", stop_after_removing),
            pytest.raises(KeyboardInterrupt),
        ):
            self._run(grobid, tmp_path / "pdfs", ws, after)
        reopened = Workspace.load(ws.path)
        self._corpus(ws.path)
        self._run(grobid, tmp_path / "pdfs", reopened, after)

        fresh = self._workspace(tmp_path / "fresh", None)
        fresh_after = {k: v for k, v in after.items() if k not in left_out}
        self._run(grobid, tmp_path / "fresh-pdfs", fresh, fresh_after)
        assert self._corpus(ws.path) == self._corpus(fresh.path)


class TestLockedArticles:
    """A rerun can't move or replace a PDF's locked article (issue #72)."""

    URL = TestEarlierExtractions.URL
    grobid = TestEarlierExtractions.grobid

    @pytest.mark.usefixtures("no_rate_limit")
    @pytest.mark.parametrize(
        "was_valid", [True, False], ids=["valid-to-incomplete", "incomplete-to-valid"]
    )
    @pytest.mark.parametrize(
        "lock",
        [
            "locked",
            pytest.param(
                "read-only",
                marks=pytest.mark.skipif(
                    hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root can write to a read-only file",
                ),
            ),
        ],
    )
    def test_locked_article_changing_folder_is_an_error(
        self, tmp_path, grobid, refuse_paths, was_valid, lock
    ) -> None:
        """The PDF is an error and its article stays where it was; later PDFs
        are saved and the workspace opens. Once unlocked, a rerun moves it.
        A read-only file (on Windows, one that can be renamed but not
        deleted) stays where it is, as when it's replaced in its folder."""
        E = TestEarlierExtractions
        ws = E._workspace(tmp_path / "ws", "10.1/pmc")
        first_spec = {"a": ("10.1/a", was_valid)}
        with E._incomplete(first_spec):
            first = E._run(grobid, tmp_path / "pdfs", ws, E._dois(first_spec))
        article = Path(first["results"][0]["jats_path"])
        saved = article.read_text(encoding="utf-8")
        if lock == "locked":
            refuse_paths.add(article)
        else:
            os.chmod(article, stat.S_IREAD)

        spec = {"a": ("10.1/a", not was_valid), "b": "10.1/b"}
        with E._incomplete(spec):
            result = E._run(
                grobid, tmp_path / "pdfs", Workspace.load(ws.path), E._dois(spec)
            )
        records = {Path(r["pdf_path"]).stem: r for r in result["results"]}
        assert (result["errors"], result["valid"]) == (1, 1)
        assert records["a"]["notes"][0].startswith("processing_error:")
        assert records["b"]["jats_path"]
        assert article.read_text(encoding="utf-8") == saved
        other = ws.path / ("incomplete" if was_valid else "valid") / article.name
        assert not other.exists()
        files, _ = E._corpus(ws.path)
        assert article.relative_to(ws.path).as_posix() in files
        assert [p.name for p in ws.path.glob("*/.*")] == []

        refuse_paths.clear()
        os.chmod(article, stat.S_IREAD | stat.S_IWRITE)
        with E._incomplete(spec):
            E._run(grobid, tmp_path / "pdfs", Workspace.load(ws.path), E._dois(spec))
        fresh = E._workspace(tmp_path / "fresh", "10.1/pmc")
        with E._incomplete(spec):
            E._run(grobid, tmp_path / "fresh-pdfs", fresh, E._dois(spec))
        assert E._corpus(ws.path) == E._corpus(fresh.path)

    @pytest.mark.usefixtures("no_rate_limit")
    def test_locked_article_changing_folder_without_a_workspace(
        self, tmp_path, grobid, refuse_paths
    ) -> None:
        """Without a workspace, the article stays the only copy, in its old
        folder, until it can be moved."""
        E = TestEarlierExtractions
        out = tmp_path / "out"
        pdfs = tmp_path / "pdfs"
        pdfs.mkdir()
        (pdfs / "a.pdf").write_bytes(b"%PDF-1.4 a")
        grobid.update(a="10.1/a")
        first = process_pdf_batch(pdfs, out, None, save_tei=False)
        article = Path(first["results"][0]["jats_path"])
        refuse_paths.add(article)
        with E._incomplete({"a": ("10.1/a", False)}):
            result = process_pdf_batch(pdfs, out, None, save_tei=False)
        assert result["errors"] == 1
        assert sorted(out.glob("*/*.xml")) == [article]

        refuse_paths.clear()
        with E._incomplete({"a": ("10.1/a", False)}):
            result = process_pdf_batch(pdfs, out, None, save_tei=False)
        assert result["incomplete"] == 1
        assert sorted(out.glob("*/*.xml")) == [out / "incomplete" / article.name]


class TestCliPdfBatch:
    """Tests for text-fetch pdf batch CLI command."""

    @pytest.mark.usefixtures("ocrmypdf_on_path")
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

    def test_ocr_without_ocrmypdf_exits_before_creating_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requests_mock
    ) -> None:
        monkeypatch.setattr("text_fetch.ocr.find_ocrmypdf", lambda: None)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "scan.pdf").write_bytes(b"%PDF-1.4 scan")
        workspace = tmp_path / "corpus"
        result = CliRunner().invoke(
            cli,
            [
                "pdf",
                "batch",
                "--dir",
                str(pdf_dir),
                "--out",
                str(workspace),
                "--workspace",
                str(workspace),
                "--ocr",
            ],
        )
        assert result.exit_code == 1
        assert "OCR needs OCRmyPDF" in result.output
        assert not workspace.exists()
        assert requests_mock.call_count == 0

    def test_ocr_setup_failure_mid_run_exits_with_an_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requests_mock,
        fake_ocrmypdf,
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "scan.pdf").write_bytes(b"%PDF-1.4 scan")
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 scan"] = [3]
        result = CliRunner().invoke(
            cli,
            [
                "pdf",
                "batch",
                "--dir",
                str(pdf_dir),
                "--out",
                str(tmp_path / "out"),
                "--ocr",
            ],
        )
        assert result.exit_code == 1
        assert "OCRmyPDF exited with code 3" in result.output
        assert "Processing complete" not in result.output

    @pytest.mark.usefixtures("no_rate_limit")
    def test_summary_counts_ocr_failures(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requests_mock,
        fake_ocrmypdf,
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        for name in ["locked", "scan"]:
            (pdf_dir / f"{name}.pdf").write_bytes(f"%PDF-1.4 {name}".encode())
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 locked"] = [8]
        requests_mock.post(
            "http://localhost:8070/api/processFulltextDocument",
            text=TestPdfBatchOCR._tei,
        )
        result = CliRunner().invoke(
            cli,
            [
                "pdf",
                "batch",
                "--dir",
                str(pdf_dir),
                "--out",
                str(tmp_path / "out"),
                "--ocr",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "OCR failed: 1 " in result.output

    @pytest.mark.usefixtures("no_rate_limit")
    def test_summary_counts_earlier_articles_removed_and_kept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requests_mock,
        fake_ocrmypdf,
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "scan.pdf").write_bytes(b"%PDF-1.4 scan")
        corpus = tmp_path / "corpus"
        ws = Workspace.init(corpus)
        ws.add_file("<article/>", "10.1234/scan", "pmc", "s", True, "PMC1.xml")
        # The first extraction finds no DOI: OCR fails.
        fake_ocrmypdf.exit_codes[b"%PDF-1.4 scan"] = [7]

        def tei(request, context) -> str:
            ocrd = b"OCR:%PDF-1.4" in request.body
            doi = '<idno type="DOI">10.1234/scan</idno>' if ocrd else ""
            return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader>
                <fileDesc><titleStmt><title>scan</title></titleStmt>
                <sourceDesc>{doi}</sourceDesc></fileDesc></teiHeader></TEI>"""

        requests_mock.post(
            "http://localhost:8070/api/processFulltextDocument", text=tei
        )
        args = [
            "pdf",
            "batch",
            "--dir",
            str(pdf_dir),
            "--out",
            str(corpus),
            "--workspace",
            str(corpus),
            "--ocr",
        ]
        assert CliRunner().invoke(cli, args).exit_code == 0
        [earlier] = corpus.glob("*/*.jats.xml")
        # The PMC article, deleted by hand, can't show the earlier one is stale.
        (corpus / "valid" / "PMC1.xml").rename(tmp_path / "PMC1.xml")
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "Earlier articles kept: 1 " in result.output
        assert "Earlier articles removed" not in result.output
        assert earlier.is_file()

        (tmp_path / "PMC1.xml").rename(corpus / "valid" / "PMC1.xml")
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "Earlier articles removed: 1 " in result.output
        assert "Earlier articles kept" not in result.output
        assert not earlier.exists()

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
