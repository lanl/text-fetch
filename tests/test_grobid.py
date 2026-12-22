"""Tests for GROBID client."""

import gzip
import os
from unittest.mock import patch

import pytest
from lxml import etree

from text_fetch.grobid import GROBIDClient, GROBIDOCRError
from text_fetch.ocr import OCRFailedError


def _stylesheet(body):
    return (
        '<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">'
        f"{body}</xsl:stylesheet>"
    )


def _title_template(prefix):
    return _stylesheet(
        f'<xsl:template match="/"><article>{prefix}:<xsl:value-of select="/TEI/title"/>'
        "</article></xsl:template>"
    )


def _article_text(client, stylesheet, title):
    result = client.tei_to_jats(f"<TEI><title>{title}</title></TEI>", stylesheet)
    assert result is not None
    return etree.fromstring(result.encode()).text


class TestGROBIDClient:
    """Tests for GROBIDClient."""

    def test_is_available_success(self, requests_mock):
        """is_available returns True when GROBID responds."""
        requests_mock.get("http://localhost:8070/api/isalive", status_code=200)
        client = GROBIDClient()
        assert client.is_available() is True

    def test_is_available_failure(self, requests_mock):
        """is_available returns False when GROBID is down."""
        requests_mock.get("http://localhost:8070/api/isalive", status_code=500)
        client = GROBIDClient()
        assert client.is_available() is False

    def test_is_available_connection_error(self, requests_mock):
        """is_available returns False on connection error."""
        import requests

        requests_mock.get(
            "http://localhost:8070/api/isalive",
            exc=requests.exceptions.ConnectionError,
        )
        client = GROBIDClient()
        assert client.is_available() is False

    def test_process_pdf_success(self, requests_mock):
        """process_pdf returns TEI on success."""
        tei_response = '<?xml version="1.0"?><TEI>...</TEI>'
        requests_mock.post(
            "http://localhost:8070/api/processFulltextDocument",
            text=tei_response,
        )
        client = GROBIDClient()
        result = client.process_pdf(b"fake pdf content")
        assert result == tei_response

    def test_process_pdf_header_only(self, requests_mock):
        """process_pdf uses header endpoint when full_text=False."""
        tei_response = '<?xml version="1.0"?><TEI>header</TEI>'
        requests_mock.post(
            "http://localhost:8070/api/processHeaderDocument",
            text=tei_response,
        )
        client = GROBIDClient()
        result = client.process_pdf(b"fake pdf content", full_text=False)
        assert result == tei_response

    def test_process_pdf_failure(self, requests_mock):
        """process_pdf returns None on error."""
        requests_mock.post(
            "http://localhost:8070/api/processFulltextDocument",
            status_code=500,
            text="Internal Server Error",
        )
        client = GROBIDClient()
        result = client.process_pdf(b"fake pdf content")
        assert result is None

    def test_process_pdf_connection_error(self, requests_mock):
        """process_pdf returns None on connection error."""
        import requests

        requests_mock.post(
            "http://localhost:8070/api/processFulltextDocument",
            exc=requests.exceptions.ConnectionError,
        )
        client = GROBIDClient()
        result = client.process_pdf(b"fake pdf content")
        assert result is None

    def test_custom_url(self):
        """Custom URL is used."""
        client = GROBIDClient(url="http://grobid.example.com:8080/")
        assert client.url == "http://grobid.example.com:8080"

    def test_custom_url_no_trailing_slash(self):
        """URL trailing slash is stripped."""
        client = GROBIDClient(url="http://grobid.example.com:8080")
        assert client.url == "http://grobid.example.com:8080"

    def test_default_url(self):
        """Default URL is localhost:8070."""
        client = GROBIDClient()
        assert client.url == "http://localhost:8070"

    def test_custom_timeout(self):
        """Custom timeout is set."""
        client = GROBIDClient(timeout=600)
        assert client.timeout == 600

    def test_tei_to_jats_invalid_xslt(self, tmp_path):
        """tei_to_jats returns None with invalid XSLT."""
        xslt_path = tmp_path / "invalid.xsl"
        xslt_path.write_text("not valid xslt")
        client = GROBIDClient()
        result = client.tei_to_jats("<TEI/>", xslt_path)
        assert result is None

    def test_tei_to_jats_missing_xslt(self):
        """tei_to_jats returns None with missing XSLT file."""
        client = GROBIDClient()
        result = client.tei_to_jats("<TEI/>", "/nonexistent/path.xsl")
        assert result is None

    def test_tei_reuses_a_stylesheet_until_its_contents_change(self, tmp_path):
        path = tmp_path / "local.xsl"
        path.write_text(_title_template("A"), encoding="utf-8")
        client = GROBIDClient()
        with patch.object(etree, "XSLT", wraps=etree.XSLT) as compile_xslt:
            assert _article_text(client, path, "First") == "A:First"
            assert _article_text(client, str(path), "Second") == "A:Second"
            assert compile_xslt.call_count == 1

            previous = path.stat()
            path.write_text(_title_template("B"), encoding="utf-8")
            os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            assert _article_text(client, path, "Third") == "B:Third"
            assert compile_xslt.call_count == 2

    def test_compressed_stylesheet(self, tmp_path):
        path = tmp_path / "local.xsl.gz"
        path.write_bytes(gzip.compress(_title_template("A").encode()))
        # Transparent gzip support is optional in libxml2 builds.
        try:
            etree.parse(str(path))
        except (OSError, etree.XMLSyntaxError):
            pytest.skip("libxml2 cannot read gzip-compressed stylesheets")
        assert _article_text(GROBIDClient(), path, "First") == "A:First"

    @pytest.mark.parametrize("directive", ["include", "import"])
    def test_relative_stylesheet_dependencies_and_file_uri(self, tmp_path, directive):
        parts = tmp_path / "parts"
        parts.mkdir()
        child = parts / "template.xsl"
        child.write_text(_title_template("A"), encoding="utf-8")
        main = tmp_path / "main stylesheet.xsl"
        main.write_text(
            _stylesheet(f'<xsl:{directive} href="parts/template.xsl"/>'),
            encoding="utf-8",
        )
        client = GROBIDClient()

        assert _article_text(client, main, "First") == "A:First"
        child.write_text(_title_template("B"), encoding="utf-8")
        assert _article_text(client, main, "Second") == "B:Second"
        assert _article_text(client, main.as_uri(), "Third") == "B:Third"


class TestGROBIDOCR:
    """process_pdf(ocr=True) runs OCRmyPDF and sends its output to GROBID."""

    URL = "http://localhost:8070/api/processFulltextDocument"

    def test_sends_ocrmypdf_output_without_probing_or_an_ocr_field(
        self, requests_mock, fake_ocrmypdf
    ):
        """GROBID gets the OCR'd PDF in a single request and no `ocr` field."""
        requests_mock.post(self.URL, text="<TEI/>")
        assert GROBIDClient().process_pdf(b"%PDF scan", ocr=True) == "<TEI/>"
        assert fake_ocrmypdf.inputs == [b"%PDF scan"]
        [request] = requests_mock.request_history
        assert b"OCR:%PDF scan" in request.body
        assert b'name="ocr"' not in request.body

    def test_without_ocr_sends_the_original(self, requests_mock, fake_ocrmypdf):
        """Control: OCRmyPDF never runs unless OCR is requested."""
        requests_mock.post(self.URL, text="<TEI/>")
        GROBIDClient().process_pdf(b"%PDF born digital")
        assert fake_ocrmypdf.inputs == []
        assert b"%PDF born digital" in requests_mock.last_request.body

    def test_missing_ocrmypdf_raises_before_any_request(
        self, requests_mock, monkeypatch
    ):
        monkeypatch.setattr("text_fetch.ocr.find_ocrmypdf", lambda: None)
        with pytest.raises(GROBIDOCRError, match="OCRmyPDF"):
            GROBIDClient().process_pdf(b"%PDF scan", ocr=True)
        assert requests_mock.call_count == 0

    def test_ocr_failure_raises_before_any_request(self, requests_mock, fake_ocrmypdf):
        fake_ocrmypdf.exit_codes[b"%PDF locked"] = [8]
        with pytest.raises(OCRFailedError, match="code 8"):
            GROBIDClient().process_pdf(b"%PDF locked", ocr=True)
        assert requests_mock.call_count == 0

    def test_old_error_name_catches_every_ocr_failure(
        self, requests_mock, fake_ocrmypdf
    ):
        """Callers that caught GROBIDOCRError still catch per-file failures."""
        fake_ocrmypdf.exit_codes[b"%PDF locked"] = [8]
        with pytest.raises(GROBIDOCRError) as caught:
            GROBIDClient().pdf_to_jats(b"%PDF locked", "unused.xsl", ocr=True)
        assert isinstance(caught.value, OCRFailedError)
        assert requests_mock.call_count == 0
