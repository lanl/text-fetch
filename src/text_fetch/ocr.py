"""Add a text layer to scanned PDFs with OCRmyPDF before GROBID reads them.

GROBID does no OCR: it reads the text layer a PDF already has, and a scanned
page without one yields no text. OCRmyPDF runs Tesseract on those pages and
writes a PDF that GROBID can read.
"""

from __future__ import annotations

__all__ = [
    "OCRMYPDF_ARGS",
    "OCRError",
    "OCRFailedError",
    "OCRUnavailableError",
    "find_ocrmypdf",
    "ocr_pdf",
    "require_ocrmypdf",
]

import shutil
import subprocess
import tempfile
from pathlib import Path

# OCR only the pages that have no text layer, fix sideways and skewed scans,
# and write a plain PDF: PDF/A conversion can run the whole file through
# Ghostscript and change pages that already had good text. OCRmyPDF 17 renamed
# --skip-text to --mode skip; --skip-text works in every version.
OCRMYPDF_ARGS = ("--skip-text", "--rotate-pages", "--deskew", "--output-type", "pdf")

INSTALL_HINT = (
    "Install OCRmyPDF, which also installs Tesseract: `brew install ocrmypdf` on "
    "macOS, `sudo apt install ocrmypdf` on Debian or Ubuntu. "
    "See 'OCR for scanned PDFs' in the README."
)

# OCRmyPDF exit codes that mean it can't OCR any file, so retrying file by file
# would only repeat the failure.
_SETUP_EXIT_CODES = {
    1: "bad arguments",
    3: "a missing dependency such as Tesseract or Ghostscript",
    9: "an invalid configuration",
}


class OCRError(Exception):
    """OCR was requested and could not be done."""


class OCRUnavailableError(OCRError):
    """OCRmyPDF is missing or can't run, so no PDF can be OCR'd."""


class OCRFailedError(OCRError):
    """OCRmyPDF could not process one PDF."""


def find_ocrmypdf() -> str | None:
    """Return the path of the `ocrmypdf` executable, or None."""
    return shutil.which("ocrmypdf")


def require_ocrmypdf() -> str:
    """Return the path of `ocrmypdf`.

    Raises:
        OCRUnavailableError: If `ocrmypdf` is not on PATH.
    """
    path = find_ocrmypdf()
    if path is None:
        raise OCRUnavailableError(
            f"OCR needs OCRmyPDF, which is not on PATH. {INSTALL_HINT}"
        )
    return path


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def ocr_pdf(pdf_content: bytes) -> bytes:
    """Add a text layer to the pages of a PDF that have none.

    Pages that already have text are copied unchanged, so a born-digital PDF
    comes back with the same text.

    Args:
        pdf_content: PDF file bytes.

    Returns:
        The bytes of the PDF written by OCRmyPDF.

    Raises:
        OCRUnavailableError: If OCRmyPDF is missing or reports a setup problem
            that would stop it from OCRing any file.
        OCRFailedError: If OCRmyPDF could not process this PDF (for example,
            an encrypted or damaged file).
    """
    executable = require_ocrmypdf()
    with tempfile.TemporaryDirectory(prefix="text-fetch-ocr-") as tmp:
        source = Path(tmp) / "input.pdf"
        target = Path(tmp) / "output.pdf"
        source.write_bytes(pdf_content)
        try:
            completed = subprocess.run(
                [executable, *OCRMYPDF_ARGS, str(source), str(target)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError as exc:
            raise OCRUnavailableError(
                f"Could not run OCRmyPDF ({executable}): {exc}. {INSTALL_HINT}"
            ) from exc

        code = completed.returncode
        detail = _last_line(completed.stderr)
        if code in _SETUP_EXIT_CODES:
            raise OCRUnavailableError(
                f"OCRmyPDF exited with code {code} ({_SETUP_EXIT_CODES[code]}): "
                f"{detail}. {INSTALL_HINT}"
            )
        if code != 0:
            raise OCRFailedError(f"OCRmyPDF exited with code {code}: {detail}")
        try:
            return target.read_bytes()
        except OSError as exc:
            raise OCRFailedError(f"OCRmyPDF wrote no output: {exc}") from exc
