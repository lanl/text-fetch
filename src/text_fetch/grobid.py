"""GROBID client for PDF→TEI→JATS conversion."""

from __future__ import annotations

__all__ = ["GROBIDClient", "GROBIDOCRError", "get_default_xslt_path"]

import logging
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import requests
from lxml import etree

from .common import RateLimiter
from .ocr import OCRError, ocr_pdf

logger = logging.getLogger(__name__)


# Older name for the errors raised when OCR is requested and can't be done.
# GROBID itself does no OCR; text-fetch runs OCRmyPDF before sending the PDF.
GROBIDOCRError = OCRError


def get_default_xslt_path() -> Path:
    """Get path to bundled tei2jats.xsl stylesheet.

    Returns:
        Path to the XSLT file bundled with the package.
    """
    return Path(str(files("text_fetch.data").joinpath("tei2jats.xsl")))


class GROBIDClient:
    """GROBID PDF→TEI conversion client."""

    DEFAULT_URL = "http://localhost:8070"

    def __init__(
        self,
        url: str | None = None,
        timeout: int = 300,
    ) -> None:
        """Initialize GROBID client.

        Args:
            url: GROBID service URL (default: localhost:8070).
            timeout: Request timeout in seconds.
        """
        self.url = (url or self.DEFAULT_URL).rstrip("/")
        self.timeout = timeout
        self._stylesheets: dict[Path, tuple[bytes, etree.XSLT]] = {}
        self.limiter = RateLimiter(1.0)  # 1 req/sec to avoid overload

    def is_available(self) -> bool:
        """Check if GROBID service is available."""
        try:
            resp = requests.get(f"{self.url}/api/isalive", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def process_pdf(
        self,
        pdf_content: bytes,
        full_text: bool = True,
        ocr: bool = False,
        consolidate_header: bool = True,
    ) -> str | None:
        """Convert PDF to TEI XML.

        Args:
            pdf_content: PDF file bytes.
            full_text: If True, use processFulltextDocument endpoint.
            ocr: If True, run OCRmyPDF on the PDF first, so pages without a
                text layer (scans) get one. GROBID itself does no OCR.
            consolidate_header: If True, consolidate header for better metadata.

        Returns:
            TEI XML string or None on failure.

        Raises:
            OCRUnavailableError: If `ocr` is set and OCRmyPDF is missing or
                can't run.
            OCRFailedError: If `ocr` is set and OCRmyPDF could not process
                this PDF. Both are `OCRError`s, also importable as
                `GROBIDOCRError`.
        """
        if ocr:
            pdf_content = ocr_pdf(pdf_content)

        self.limiter.wait()
        endpoint = "processFulltextDocument" if full_text else "processHeaderDocument"
        url = f"{self.url}/api/{endpoint}"

        # Build form data
        data: dict[str, str] = {}
        if consolidate_header:
            data["consolidateHeader"] = "1"

        try:
            resp = requests.post(
                url,
                files={"input": ("document.pdf", pdf_content, "application/pdf")},
                data=data if data else None,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return resp.text
            logger.warning("GROBID returned %d: %s", resp.status_code, resp.text[:200])
            return None
        except requests.RequestException as e:
            logger.error("GROBID request failed: %s", e)
            return None

    def _stylesheet(self, xslt_path: Path | str) -> etree.XSLT:
        """Reuse a standalone stylesheet until the file changes."""
        path = Path(xslt_path).absolute()
        if not path.is_file():
            # Preserve the URI inputs understood by libxml2.
            return etree.XSLT(etree.parse(str(xslt_path)))
        contents = path.read_bytes()
        if contents.startswith(b"\x1f\x8b"):
            return etree.XSLT(etree.parse(str(path)))
        cached = self._stylesheets.get(path)
        if cached and cached[0] == contents:
            return cached[1]

        document = etree.parse(BytesIO(contents), base_url=path.as_uri())
        transform = etree.XSLT(document)
        # An included or imported stylesheet can change independently.
        ns = "{http://www.w3.org/1999/XSL/Transform}"
        if (
            document.find(f"{ns}include") is None
            and document.find(f"{ns}import") is None
        ):
            self._stylesheets[path] = (contents, transform)
        return transform

    def tei_to_jats(
        self,
        tei_xml: str,
        xslt_path: Path | str,
        *,
        corpus_source: str | None = None,
    ) -> str | None:
        """Convert TEI XML to JATS XML via XSLT.

        Args:
            tei_xml: TEI XML string from GROBID.
            xslt_path: Path to tei2jats.xsl stylesheet.
            corpus_source: Optional corpus-relative POSIX path to attach as
                ``<article-id pub-id-type="publisher-id" specific-use="corpus-source">``.

        Returns:
            JATS XML string or None on failure.
        """
        try:
            transform = self._stylesheet(xslt_path)
            tei_doc = etree.fromstring(tei_xml.encode("utf-8"))
            if corpus_source:
                jats_doc = transform(
                    tei_doc,
                    **{"corpus-source": etree.XSLT.strparam(corpus_source)},  # type: ignore[arg-type]
                )
            else:
                jats_doc = transform(tei_doc)
            return etree.tostring(jats_doc, encoding="unicode", pretty_print=True)
        except Exception as e:
            logger.error("TEI to JATS conversion failed: %s", e)
            return None

    def pdf_to_jats(
        self,
        pdf_content: bytes,
        xslt_path: Path | str,
        ocr: bool = False,
        *,
        corpus_source: str | None = None,
    ) -> str | None:
        """Full pipeline: PDF → TEI → JATS.

        Args:
            pdf_content: PDF file bytes.
            xslt_path: Path to tei2jats.xsl stylesheet.
            ocr: If True, run OCRmyPDF on the PDF first (see `process_pdf`).
            corpus_source: Optional corpus-relative POSIX path to embed in JATS.

        Returns:
            JATS XML string or None on failure.

        Raises:
            OCRError: If `ocr` is set and OCR can't be done (see `process_pdf`).
        """
        tei = self.process_pdf(pdf_content, ocr=ocr)
        if not tei:
            return None
        return self.tei_to_jats(tei, xslt_path, corpus_source=corpus_source)
