"""Tests for running OCRmyPDF on scanned PDFs before GROBID."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from text_fetch.ocr import OCRFailedError, OCRUnavailableError, ocr_pdf


def test_runs_ocrmypdf_on_pages_without_text(fake_ocrmypdf) -> None:
    """OCR only pages without text, and write a plain PDF rather than PDF/A."""
    assert ocr_pdf(b"%PDF scan") == b"OCR:%PDF scan"
    [argv] = fake_ocrmypdf.argv
    assert argv[0] == "/path/to/ocrmypdf"
    # --force-ocr would rasterize born-digital pages and replace their text.
    assert "--skip-text" in argv
    assert "--force-ocr" not in argv
    assert argv[argv.index("--output-type") + 1] == "pdf"
    assert fake_ocrmypdf.inputs == [b"%PDF scan"]


def test_removes_its_temporary_files(fake_ocrmypdf) -> None:
    ocr_pdf(b"%PDF scan")
    [argv] = fake_ocrmypdf.argv
    assert not Path(argv[-1]).parent.exists()


def test_missing_ocrmypdf_says_how_to_install(monkeypatch) -> None:
    monkeypatch.setattr("text_fetch.ocr.find_ocrmypdf", lambda: None)
    with pytest.raises(OCRUnavailableError, match="brew install ocrmypdf"):
        ocr_pdf(b"%PDF scan")


@pytest.mark.parametrize("code", [1, 3, 9])
def test_setup_exit_codes_mean_ocr_is_unavailable(fake_ocrmypdf, code) -> None:
    """Bad arguments, a missing dependency or a bad config fail every file."""
    fake_ocrmypdf.exit_codes[b"%PDF scan"] = [code]
    with pytest.raises(OCRUnavailableError, match=f"code {code}.*fake failure"):
        ocr_pdf(b"%PDF scan")


@pytest.mark.parametrize("code", [2, 4, 5, 6, 7, 8, 10, 15])
def test_other_exit_codes_fail_only_this_file(fake_ocrmypdf, code) -> None:
    fake_ocrmypdf.exit_codes[b"%PDF scan"] = [code]
    with pytest.raises(OCRFailedError, match=f"code {code}: ERROR - fake failure"):
        ocr_pdf(b"%PDF scan")


def test_success_without_output_is_a_failure(fake_ocrmypdf) -> None:
    fake_ocrmypdf.write_output = False
    with pytest.raises(OCRFailedError, match="no output"):
        ocr_pdf(b"%PDF scan")


def test_unrunnable_executable_means_ocr_is_unavailable(
    monkeypatch, ocrmypdf_on_path
) -> None:
    def refuse(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        raise PermissionError("Permission denied")

    monkeypatch.setattr("text_fetch.ocr.subprocess.run", refuse)
    with pytest.raises(OCRUnavailableError, match="Permission denied"):
        ocr_pdf(b"%PDF scan")


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX script on PATH")
class TestRealSubprocess:
    """Run a stand-in `ocrmypdf` script found on PATH."""

    @pytest.fixture
    def install(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        def install(body: str) -> None:
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            script = bin_dir / "ocrmypdf"
            script.write_text(f"#!{sys.executable}\nimport sys, pathlib\n{body}\n")
            script.chmod(script.stat().st_mode | stat.S_IXUSR)
            monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

        return install

    def test_passes_arguments_and_reads_the_output(self, install) -> None:
        install(
            "src, dst = pathlib.Path(sys.argv[-2]), pathlib.Path(sys.argv[-1])\n"
            "dst.write_bytes(' '.join(sys.argv[1:-2]).encode() + b'|' + src.read_bytes())"
        )
        flags, _, original = ocr_pdf(b"%PDF scan").partition(b"|")
        assert original == b"%PDF scan"
        assert flags.split()[0] == b"--skip-text"

    def test_reads_errors_that_are_not_utf8(self, install) -> None:
        install("sys.stderr.buffer.write(b'ERROR - bad byte \\xff\\n')\nsys.exit(8)")
        with pytest.raises(OCRFailedError, match="code 8: ERROR - bad byte"):
            ocr_pdf(b"%PDF scan")

    def test_reports_the_last_line_of_its_errors(self, install) -> None:
        install(
            "print('   INFO - starting', file=sys.stderr)\n"
            "print('  ERROR - Input PDF is encrypted', file=sys.stderr)\n"
            "sys.exit(8)"
        )
        with pytest.raises(
            OCRFailedError, match="code 8: ERROR - Input PDF is encrypted$"
        ):
            ocr_pdf(b"%PDF locked")
