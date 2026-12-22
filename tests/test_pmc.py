"""Unit tests for PMC JATS validation, article saving, and fetch_pmc()."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from text_fetch.pmc import (
    BODY_MIN_CHARS,
    JATSValidator,
    ManifestEntry,
    ValidationResult,
    ValidationStatus,
    compute_sha256,
    fetch_pmc,
    read_manifest,
    save_pmc_article,
    write_manifest,
)
from text_fetch.query import SearchConfig


class TestValidationStatus:
    """Tests for ValidationStatus enum."""

    def test_status_values(self):
        """Status enum has expected values."""
        assert ValidationStatus.VALID.value == "valid"
        assert ValidationStatus.INCOMPLETE.value == "incomplete"
        assert ValidationStatus.INVALID.value == "invalid"


class TestValidationResult:
    """Tests for ValidationResult dataclass."""

    def test_to_dict(self):
        """to_dict converts to JSON-serializable dict."""
        result = ValidationResult(
            status=ValidationStatus.VALID,
            has_title=True,
            has_abstract=True,
            has_body=True,
            body_chars=1500,
            errors=[],
            pmcid="PMC12345",
        )
        d = result.to_dict()
        assert d["status"] == "valid"
        assert d["has_title"] is True
        assert d["pmcid"] == "PMC12345"
        assert d["body_chars"] == 1500

    def test_to_dict_with_errors(self):
        """to_dict includes error list."""
        result = ValidationResult(
            status=ValidationStatus.INCOMPLETE,
            has_title=False,
            has_abstract=True,
            has_body=True,
            errors=["Missing or empty <article-title>"],
        )
        d = result.to_dict()
        assert d["status"] == "incomplete"
        assert "Missing or empty <article-title>" in d["errors"]


class TestJATSValidator:
    """Tests for JATSValidator class."""

    # Sample complete JATS document (body must be >1000 chars)
    COMPLETE_JATS = """<?xml version="1.0"?>
<article article-type="research-article">
<front>
<article-meta>
<article-id pub-id-type="pmcid">PMC12345</article-id>
<title-group>
<article-title>A Complete Research Article Title</article-title>
</title-group>
<abstract>
<p>This is the abstract of the article. It contains a summary of the
research findings and methodology used in this study.</p>
</abstract>
</article-meta>
</front>
<body>
<sec>
<title>Introduction</title>
<p>This is the introduction section with substantial content.
We present our research on an important topic that has significant
implications for the field. The methodology we employed was carefully
designed to ensure reproducibility and scientific rigor. Our work builds
upon decades of prior research in this domain and aims to address key
gaps in current understanding of the underlying mechanisms.</p>
</sec>
<sec>
<title>Methods</title>
<p>Our methods section describes the experimental procedures in detail.
We collected data from multiple sources and analyzed it using statistical
techniques. The sample size was determined based on power analysis to
ensure adequate statistical power for detecting meaningful effect sizes.
All experiments were conducted in triplicate and results were validated
using independent replication studies performed at collaborating institutions.</p>
</sec>
<sec>
<title>Results</title>
<p>The results section presents our findings. We observed significant
differences between treatment and control groups. Statistical analysis
confirmed the validity of our hypotheses with p-values below 0.05. The
effect sizes observed were consistent with theoretical predictions and
comparable to those reported in related studies in the literature.</p>
</sec>
<sec>
<title>Discussion</title>
<p>In the discussion, we interpret our results in the context of existing
literature. Our findings support previous research while also providing
new insights into the mechanisms underlying the observed phenomena. We
discuss the implications of our work for future research directions and
potential applications in clinical and industrial settings.</p>
</sec>
</body>
</article>"""

    # Article missing abstract
    NO_ABSTRACT_JATS = """<?xml version="1.0"?>
<article>
<front>
<article-meta>
<title-group>
<article-title>Article Without Abstract</article-title>
</title-group>
</article-meta>
</front>
<body>
<p>This is body content repeated many times to meet the minimum length
requirement. This is body content repeated many times to meet the minimum
length requirement. This is body content repeated many times to meet the
minimum length requirement. This is body content repeated many times.</p>
<p>More content here to ensure we have enough characters in the body
for the validation to pass the body check at least.</p>
</body>
</article>"""

    # Article missing body
    NO_BODY_JATS = """<?xml version="1.0"?>
<article>
<front>
<article-meta>
<title-group>
<article-title>Article Without Body Content</article-title>
</title-group>
<abstract>
<p>This article has an abstract but no body content.</p>
</abstract>
</article-meta>
</front>
</article>"""

    # Article with empty title
    EMPTY_TITLE_JATS = """<?xml version="1.0"?>
<article>
<front>
<article-meta>
<title-group>
<article-title></article-title>
</title-group>
<abstract><p>Abstract content here.</p></abstract>
</article-meta>
</front>
<body><p>Body content here repeated many times to meet length requirement.
Body content here repeated many times. Body content here repeated.</p>
<p>More body content to ensure we meet the minimum character threshold
for the body validation check to pass successfully.</p></body>
</article>"""

    # Article with short body
    SHORT_BODY_JATS = """<?xml version="1.0"?>
<article>
<front>
<article-meta>
<title-group>
<article-title>Article With Short Body</article-title>
</title-group>
<abstract><p>This is the abstract.</p></abstract>
</article-meta>
</front>
<body><p>Short body.</p></body>
</article>"""

    # Invalid XML
    INVALID_XML = """<?xml version="1.0"?>
<article>
<front>
<title>Unclosed tag
</article>"""

    def test_validate_complete_article(self):
        """Complete article is marked valid."""
        validator = JATSValidator()
        result = validator.validate(self.COMPLETE_JATS)

        assert result.status == ValidationStatus.VALID
        assert result.has_title is True
        assert result.has_abstract is True
        assert result.has_body is True
        assert result.body_chars >= BODY_MIN_CHARS
        assert result.errors == []
        assert result.pmcid == "PMC12345"

    def test_validate_missing_abstract(self):
        """Article without abstract but with title is valid (litkit fallback)."""
        validator = JATSValidator(body_min_chars=100)
        result = validator.validate(self.NO_ABSTRACT_JATS)

        # New criteria: (title OR abstract) OR body >= min
        # Has title, so VALID
        assert result.status == ValidationStatus.VALID
        assert result.has_title is True
        assert result.has_abstract is False
        assert (
            "Missing or empty <abstract>" in result.errors
        )  # Error noted but still valid

    def test_validate_missing_body(self):
        """Article without body but with title+abstract is valid."""
        validator = JATSValidator()
        result = validator.validate(self.NO_BODY_JATS)

        # New criteria: (title OR abstract) OR body >= min
        # Has title AND abstract, so VALID
        assert result.status == ValidationStatus.VALID
        assert result.has_title is True
        assert result.has_abstract is True
        assert result.has_body is False
        assert any(
            "body" in e.lower() for e in result.errors
        )  # Error noted but still valid

    def test_validate_empty_title(self):
        """Article with empty title but has abstract is valid."""
        validator = JATSValidator(body_min_chars=100)
        result = validator.validate(self.EMPTY_TITLE_JATS)

        # New criteria: (title OR abstract) OR body >= min
        # Has abstract, so VALID
        assert result.status == ValidationStatus.VALID
        assert result.has_title is False
        assert (
            "Missing or empty <article-title>" in result.errors
        )  # Error noted but still valid

    def test_validate_short_body(self):
        """Article with short body but has title+abstract is valid."""
        validator = JATSValidator(body_min_chars=1000)
        result = validator.validate(self.SHORT_BODY_JATS)

        # New criteria: (title OR abstract) OR body >= min
        # Has title AND abstract, so VALID
        assert result.status == ValidationStatus.VALID
        assert result.has_body is False
        assert any(
            "too short" in e.lower() for e in result.errors
        )  # Error noted but still valid

    def test_validate_truly_incomplete(self):
        """Article with no title, no abstract, and short body is incomplete."""
        truly_incomplete_xml = """<?xml version="1.0"?>
<article>
<front><article-meta>
<title-group><article-title></article-title></title-group>
</article-meta></front>
<body><p>Too short.</p></body>
</article>"""
        validator = JATSValidator(body_min_chars=800)
        result = validator.validate(truly_incomplete_xml)

        # No title, no abstract, body < 800 chars = INCOMPLETE
        assert result.status == ValidationStatus.INCOMPLETE
        assert result.has_title is False
        assert result.has_abstract is False
        assert result.has_body is False

    def test_validate_invalid_xml(self):
        """Invalid XML is marked invalid."""
        validator = JATSValidator()
        result = validator.validate(self.INVALID_XML)

        assert result.status == ValidationStatus.INVALID
        assert result.has_title is False
        assert result.has_abstract is False
        assert result.has_body is False
        assert any("parse error" in e.lower() for e in result.errors)

    @pytest.mark.parametrize(
        "namespace", ["", ' xmlns="http://jats.nlm.nih.gov"'], ids=["plain", "jats"]
    )
    def test_sub_article_and_references_do_not_supply_parent_content(self, namespace):
        xml = f"""<article{namespace}>
          <front><article-meta/></front>
          <back><ref-list><ref><element-citation>
            <article-title>Cited title</article-title>
          </element-citation></ref></ref-list></back>
          <sub-article>
            <front-stub>
              <article-id pub-id-type="pmcid">PMC999</article-id>
              <abstract><p>Commentary on the article</p></abstract>
            </front-stub>
            <body><p>{"x" * BODY_MIN_CHARS}</p></body>
          </sub-article>
        </article>"""

        result = JATSValidator().validate(xml)

        assert result.status == ValidationStatus.INCOMPLETE
        assert not result.has_title
        assert not result.has_abstract
        assert not result.has_body
        assert result.body_chars == 0
        assert result.pmcid is None

    @pytest.mark.parametrize(
        "namespace", ["", ' xmlns="http://jats.nlm.nih.gov"'], ids=["plain", "jats"]
    )
    def test_pmc_envelope_uses_the_articles_own_fields(self, namespace):
        xml = f"""<pmc-articleset><article{namespace}>
          <front><article-meta>
            <article-id pub-id-type="pmc">123</article-id>
            <title-group><article-title><italic>Title</italic></article-title></title-group>
            <abstract> </abstract><abstract><p>Second abstract</p></abstract>
          </article-meta></front>
          <body><p>{"x" * BODY_MIN_CHARS}</p></body>
        </article></pmc-articleset>"""

        result = JATSValidator().validate(xml)

        assert result.status == ValidationStatus.VALID
        assert result.has_title and result.has_abstract and result.has_body
        assert result.body_chars == BODY_MIN_CHARS
        assert result.pmcid == "PMC123"

    @pytest.mark.parametrize(
        ("length", "status"),
        [
            (BODY_MIN_CHARS - 1, ValidationStatus.INCOMPLETE),
            (BODY_MIN_CHARS, ValidationStatus.VALID),
        ],
    )
    def test_body_only_fallback(self, length, status):
        xml = f"<article><body><p>{'x' * length}</p></body></article>"
        assert JATSValidator().validate(xml).status == status

    def test_custom_body_threshold(self):
        """Custom body_min_chars is respected."""
        # With low threshold, short body passes
        validator_low = JATSValidator(body_min_chars=5)
        result_low = validator_low.validate(self.SHORT_BODY_JATS)
        assert result_low.has_body is True

        # With high threshold, short body fails
        validator_high = JATSValidator(body_min_chars=1000)
        result_high = validator_high.validate(self.SHORT_BODY_JATS)
        assert result_high.has_body is False

    def test_nested_text_extraction(self):
        """Text in nested elements is extracted correctly."""
        nested_xml = """<?xml version="1.0"?>
<article>
<front>
<article-meta>
<title-group>
<article-title>Title with <italic>nested</italic> elements</article-title>
</title-group>
<abstract><p>Abstract with <bold>bold</bold> text.</p></abstract>
</article-meta>
</front>
<body><sec><p>Body paragraph.</p></sec></body>
</article>"""
        validator = JATSValidator(body_min_chars=5)
        result = validator.validate(nested_xml)

        assert result.has_title is True
        assert result.has_abstract is True

    def test_validate_file(self, tmp_path: Path):
        """validate_file reads and validates from file."""
        xml_file = tmp_path / "test.xml"
        xml_file.write_text(self.COMPLETE_JATS, encoding="utf-8")

        validator = JATSValidator()
        result = validator.validate_file(xml_file)

        assert result.status == ValidationStatus.VALID
        assert result.pmcid == "PMC12345"

    def test_validate_file_not_found(self, tmp_path: Path):
        """validate_file handles missing file."""
        validator = JATSValidator()
        result = validator.validate_file(tmp_path / "nonexistent.xml")

        assert result.status == ValidationStatus.INVALID
        assert any("file read error" in e.lower() for e in result.errors)

    def test_validate_file_uses_xml_encoding(self, tmp_path: Path):
        path = tmp_path / "latin1.xml"
        xml = self.NO_BODY_JATS.replace(
            'version="1.0"', 'version="1.0" encoding="ISO-8859-1"'
        )
        path.write_bytes(
            xml.replace("Article Without Body Content", "Résumé").encode("latin-1")
        )

        assert JATSValidator().validate_file(path).status == ValidationStatus.VALID

    def test_validate_file_reports_unknown_xml_encoding(self, tmp_path: Path):
        path = tmp_path / "article.xml"
        path.write_bytes(b'<?xml version="1.0" encoding="unknown-encoding"?><article/>')
        assert JATSValidator().validate_file(path).status == ValidationStatus.INVALID

    def test_validate_jats_namespaced_xml(self):
        """JATS-namespaced XML (from GROBID) is validated correctly."""
        # GROBID produces JATS with namespace prefix j:
        # This must be detected properly
        namespaced_jats = """<?xml version="1.0" encoding="UTF-8"?>
<j:article xmlns:j="http://jats.nlm.nih.gov" article-type="research-article">
  <j:front>
    <j:article-meta>
      <j:title-group>
        <j:article-title>Namespaced Article Title</j:article-title>
      </j:title-group>
      <j:abstract>
        <j:sec>
          <j:p>This is the abstract text with namespace prefix.</j:p>
        </j:sec>
      </j:abstract>
    </j:article-meta>
  </j:front>
  <j:body>
    <j:sec>
      <j:title>Introduction</j:title>
      <j:p>This is body content that needs to be long enough.
      We need at least 1000 characters of body content here.
      Adding more text to ensure we reach that minimum requirement.
      Lorem ipsum dolor sit amet consectetur adipiscing elit.
      Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.
      Ut enim ad minim veniam quis nostrud exercitation ullamco laboris.
      Nisi ut aliquip ex ea commodo consequat duis aute irure dolor.
      In reprehenderit in voluptate velit esse cillum dolore eu fugiat.
      Nulla pariatur excepteur sint occaecat cupidatat non proident.
      Sunt in culpa qui officia deserunt mollit anim id est laborum.
      More content to reach the threshold for body validation.
      Sed ut perspiciatis unde omnis iste natus error sit voluptatem.
      Accusantium doloremque laudantium totam rem aperiam eaque ipsa.
      Quae ab illo inventore veritatis et quasi architecto beatae vitae.
      Dicta sunt explicabo nemo enim ipsam voluptatem quia voluptas.
      Sit aspernatur aut odit aut fugit sed quia consequuntur magni.
      Dolores eos qui ratione voluptatem sequi nesciunt neque porro.
      Quisquam est qui dolorem ipsum quia dolor sit amet consectetur.
      Adipisci velit sed quia non numquam eius modi tempora incidunt.</j:p>
    </j:sec>
  </j:body>
</j:article>"""

        validator = JATSValidator()
        result = validator.validate(namespaced_jats)

        assert result.has_title is True, "Should detect j:article-title"
        assert result.has_abstract is True, "Should detect j:abstract"
        assert result.has_body is True, (
            f"Should detect j:body (got {result.body_chars} chars)"
        )
        assert result.body_chars >= 1000, (
            f"Body should have enough content: {result.body_chars}"
        )
        assert result.status == ValidationStatus.VALID, f"Errors: {result.errors}"


class TestComputeSha256:
    """Tests for compute_sha256 function."""

    def test_string_input(self):
        """SHA256 of string is computed correctly."""
        h = compute_sha256("test content")
        assert len(h) == 64
        assert h == compute_sha256("test content")  # Deterministic

    def test_bytes_input(self):
        """SHA256 of bytes is computed correctly."""
        h = compute_sha256(b"test content")
        assert len(h) == 64

    def test_string_and_bytes_same(self):
        """String and encoded bytes produce same hash."""
        text = "test content"
        assert compute_sha256(text) == compute_sha256(text.encode("utf-8"))

    def test_different_content_different_hash(self):
        """Different content produces different hash."""
        h1 = compute_sha256("content 1")
        h2 = compute_sha256("content 2")
        assert h1 != h2


class TestManifestEntry:
    """Tests for ManifestEntry dataclass."""

    def test_to_dict(self):
        """to_dict converts to dictionary."""
        entry = ManifestEntry(
            pmcid="PMC12345",
            filename="valid/PMC12345.xml",
            status="valid",
            has_title=True,
            has_abstract=True,
            has_body=True,
            body_chars=1500,
            saved_at="2025-01-21T12:00:00Z",
            sha256="abc123",
        )
        d = entry.to_dict()
        assert d["pmcid"] == "PMC12345"
        assert d["status"] == "valid"
        assert d["sha256"] == "abc123"

    def test_from_dict(self):
        """from_dict creates entry from dictionary."""
        data = {
            "pmcid": "PMC12345",
            "filename": "valid/PMC12345.xml",
            "status": "valid",
            "has_title": True,
            "has_abstract": True,
            "has_body": True,
            "body_chars": 1500,
            "saved_at": "2025-01-21T12:00:00Z",
            "sha256": "abc123",
        }
        entry = ManifestEntry.from_dict(data)
        assert entry.pmcid == "PMC12345"
        assert entry.status == "valid"

    def test_round_trip(self):
        """to_dict and from_dict are inverse operations."""
        original = ManifestEntry(
            pmcid="PMC12345",
            filename="valid/PMC12345.xml",
            status="valid",
            has_title=True,
            has_abstract=True,
            has_body=True,
            body_chars=1500,
            saved_at="2025-01-21T12:00:00Z",
            sha256="abc123",
        )
        reconstructed = ManifestEntry.from_dict(original.to_dict())
        assert original == reconstructed


class TestManifestIO:
    """Tests for read_manifest and write_manifest functions."""

    def test_write_manifest_creates_file(self, tmp_path: Path):
        """write_manifest creates manifest.json."""
        entries = {
            "PMC12345": ManifestEntry(
                pmcid="PMC12345",
                filename="valid/PMC12345.xml",
                status="valid",
                has_title=True,
                has_abstract=True,
                has_body=True,
                body_chars=1500,
                saved_at="2025-01-21T12:00:00Z",
                sha256="abc123",
            )
        }
        result_path = write_manifest(tmp_path, entries)

        assert result_path.exists()
        assert result_path.name == "manifest.json"

    def test_write_manifest_content(self, tmp_path: Path):
        """write_manifest writes correct content."""
        entries = {
            "PMC12345": ManifestEntry(
                pmcid="PMC12345",
                filename="valid/PMC12345.xml",
                status="valid",
                has_title=True,
                has_abstract=True,
                has_body=True,
                body_chars=1500,
                saved_at="2025-01-21T12:00:00Z",
                sha256="abc123",
            ),
            "PMC67890": ManifestEntry(
                pmcid="PMC67890",
                filename="incomplete/PMC67890.xml",
                status="incomplete",
                has_title=True,
                has_abstract=False,
                has_body=True,
                body_chars=2000,
                saved_at="2025-01-21T12:00:00Z",
                sha256="def456",
            ),
        }
        write_manifest(tmp_path, entries)

        data = json.loads((tmp_path / "manifest.json").read_text())
        assert data["version"] == "1.0"
        assert data["statistics"]["total"] == 2
        assert data["statistics"]["valid"] == 1
        assert data["statistics"]["incomplete"] == 1
        assert len(data["articles"]) == 2

    def test_read_manifest_empty_dir(self, tmp_path: Path):
        """read_manifest returns empty dict for empty directory."""
        result = read_manifest(tmp_path)
        assert result == {}

    def test_read_manifest_existing(self, tmp_path: Path):
        """read_manifest reads existing manifest."""
        manifest_data = {
            "version": "1.0",
            "articles": [
                {
                    "pmcid": "PMC12345",
                    "filename": "valid/PMC12345.xml",
                    "status": "valid",
                    "has_title": True,
                    "has_abstract": True,
                    "has_body": True,
                    "body_chars": 1500,
                    "saved_at": "2025-01-21T12:00:00Z",
                    "sha256": "abc123",
                }
            ],
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data))

        result = read_manifest(tmp_path)
        assert "PMC12345" in result
        assert result["PMC12345"].sha256 == "abc123"

    def test_read_write_round_trip(self, tmp_path: Path):
        """read_manifest can read what write_manifest writes."""
        original_entries = {
            "PMC12345": ManifestEntry(
                pmcid="PMC12345",
                filename="valid/PMC12345.xml",
                status="valid",
                has_title=True,
                has_abstract=True,
                has_body=True,
                body_chars=1500,
                saved_at="2025-01-21T12:00:00Z",
                sha256="abc123",
            )
        }
        write_manifest(tmp_path, original_entries)
        read_entries = read_manifest(tmp_path)

        assert read_entries["PMC12345"].pmcid == "PMC12345"
        assert read_entries["PMC12345"].sha256 == "abc123"


class TestSavePmcArticle:
    """Tests for save_pmc_article function."""

    COMPLETE_XML = """<?xml version="1.0"?>
<article>
<front><article-meta>
<article-id pub-id-type="pmcid">PMC99999</article-id>
<title-group><article-title>Test Title</article-title></title-group>
<abstract><p>Test abstract content here.</p></abstract>
</article-meta></front>
<body>
<p>This is body content that needs to be long enough to pass validation.
We need at least 1000 characters of body content for the default threshold.
Adding more text to ensure we reach that minimum requirement here.
Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod
tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim
veniam quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea
commodo consequat. Duis aute irure dolor in reprehenderit in voluptate
velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint
occaecat cupidatat non proident sunt in culpa qui officia deserunt
mollit anim id est laborum. More content to reach the threshold.
Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium
doloremque laudantium totam rem aperiam eaque ipsa quae ab illo inventore
veritatis et quasi architecto beatae vitae dicta sunt explicabo. Nemo enim
ipsam voluptatem quia voluptas sit aspernatur aut odit aut fugit sed quia
consequuntur magni dolores eos qui ratione voluptatem sequi nesciunt.</p>
</body>
</article>"""

    # Truly incomplete: no title, no abstract, short body (< 800 chars)
    INCOMPLETE_XML = """<?xml version="1.0"?>
<article>
<front><article-meta>
<title-group><article-title></article-title></title-group>
</article-meta></front>
<body><p>Short body.</p></body>
</article>"""

    def test_save_valid_to_valid_folder(self, tmp_path: Path):
        """Valid article is saved to valid/ subfolder."""
        path, result, entry = save_pmc_article(
            "PMC12345",
            self.COMPLETE_XML,
            tmp_path,
        )

        assert path is not None
        assert path.parent.name == "valid"
        assert path.name == "PMC12345.xml"
        assert path.exists()
        assert result.status == ValidationStatus.VALID
        assert entry.status == "valid"

    def test_save_incomplete_to_incomplete_folder(self, tmp_path: Path):
        """Truly incomplete article is saved to incomplete/ subfolder."""
        # Truly incomplete: no title, no abstract, short body
        path, result, entry = save_pmc_article(
            "PMC12345",
            self.INCOMPLETE_XML,
            tmp_path,
        )

        assert path is not None
        assert path.parent.name == "incomplete"
        assert result.status == ValidationStatus.INCOMPLETE
        assert entry.status == "incomplete"

    @pytest.mark.parametrize("pmcid", ["12345", "pmc12345", "Pmc12345"])
    def test_pmcid_normalization(self, tmp_path: Path, pmcid: str):
        """PMCID is normalized to include PMC prefix."""
        path1, _, entry1 = save_pmc_article(
            pmcid,
            self.COMPLETE_XML,
            tmp_path,
        )
        assert path1 is not None
        assert path1.name == "PMC12345.xml"
        assert entry1.pmcid == "PMC12345"

    def test_preprint_manifest_uses_identifier_and_flat_filename(self, tmp_path: Path):
        article_id = "arxiv:hep-th/9901001"
        path, result, entry = save_pmc_article(article_id, self.COMPLETE_XML, tmp_path)
        assert path == tmp_path / "valid" / "arxiv_hep-th_9901001.xml"
        assert entry.pmcid == result.pmcid == article_id
        assert entry.filename == "valid/arxiv_hep-th_9901001.xml"
        write_manifest(tmp_path, {article_id: entry})
        duplicate, _, _ = save_pmc_article(
            article_id,
            self.COMPLETE_XML,
            tmp_path,
            existing_manifest=read_manifest(tmp_path),
        )
        assert duplicate is None

    @pytest.mark.parametrize(
        ("requested", "old_key"),
        [("pmc123", "pmc123"), ("arxiv:2301.12345", "PMCarxiv:2301.12345")],
    )
    def test_duplicate_in_legacy_manifest_keeps_its_filename(
        self, tmp_path: Path, requested: str, old_key: str
    ):
        _, _, exemplar = save_pmc_article("PMC1", self.COMPLETE_XML, tmp_path)
        # Windows cannot create a literal colon in a filename.
        filename = old_key.replace(":", "_") if sys.platform == "win32" else old_key
        old_entry = replace(exemplar, pmcid=old_key, filename=f"valid/{filename}.xml")
        (tmp_path / old_entry.filename).write_text(self.COMPLETE_XML)
        path, _, entry = save_pmc_article(
            requested,
            self.COMPLETE_XML,
            tmp_path,
            existing_manifest={old_key: old_entry},
        )
        assert path is None
        assert entry.filename == old_entry.filename

    def test_uppercase_request_reuses_a_mixed_case_manifest_entry(self, tmp_path: Path):
        _, _, exemplar = save_pmc_article("PMC1", self.COMPLETE_XML, tmp_path)
        old_entry = replace(exemplar, pmcid="pMc123", filename="valid/pMc123.xml")
        (tmp_path / old_entry.filename).write_text(self.COMPLETE_XML)
        write_manifest(tmp_path, {old_entry.pmcid: old_entry})
        path, _, entry = save_pmc_article(
            "PMC123",
            self.COMPLETE_XML,
            tmp_path,
            existing_manifest=read_manifest(tmp_path),
        )
        assert path is None
        assert entry.pmcid == "PMC123"
        assert entry.filename == old_entry.filename

    def test_colliding_source_ids_keep_distinct_manifest_files(self, tmp_path: Path):
        output = tmp_path / "new"
        papers = {
            "biorxiv:series/supp:1": self.COMPLETE_XML,
            "biorxiv:series_supp_1": self.COMPLETE_XML.replace(
                "Test Title", "Second title"
            ),
        }
        for article_id, xml in papers.items():
            manifest = read_manifest(output)
            _, _, entry = save_pmc_article(
                article_id, xml, output, existing_manifest=manifest
            )
            manifest[article_id] = entry
            write_manifest(output, manifest)

        manifest = read_manifest(output)
        assert {
            key: (output / entry.filename).read_text()
            for key, entry in manifest.items()
        } == papers

    def test_update_reuses_existing_mixed_case_pmc_filename(self, tmp_path: Path):
        path, _, entry = save_pmc_article("PMC123", self.COMPLETE_XML, tmp_path)
        assert path is not None
        old_file = path.with_name("pMc123.xml")
        path.rename(old_file)
        old_entry = replace(entry, pmcid="pMc123", filename="valid/pMc123.xml")
        write_manifest(tmp_path, {old_entry.pmcid: old_entry})
        new_xml = self.COMPLETE_XML.replace("Test Title", "Updated title")
        saved, _, updated = save_pmc_article(
            "PMC123", new_xml, tmp_path, existing_manifest=read_manifest(tmp_path)
        )
        assert saved == old_file
        assert (tmp_path / updated.filename).read_text() == new_xml
        assert list(old_file.parent.glob("*.xml")) == [old_file]

    def test_invalid_xml_manifest_points_to_saved_file(self, tmp_path: Path):
        path, result, entry = save_pmc_article("PMC123", "<article>", tmp_path)
        assert result.status == ValidationStatus.INVALID
        assert path == tmp_path / "incomplete" / "PMC123.xml"
        assert tmp_path / entry.filename == path

    def test_duplicate_detection_skips(self, tmp_path: Path):
        """Duplicate with same hash is skipped."""
        # First save
        path1, _, entry1 = save_pmc_article(
            "PMC12345",
            self.COMPLETE_XML,
            tmp_path,
        )
        assert path1 is not None

        # Create manifest from first save
        manifest = {"PMC12345": entry1}

        # Second save with same content
        path2, result2, entry2 = save_pmc_article(
            "PMC12345",
            self.COMPLETE_XML,
            tmp_path,
            existing_manifest=manifest,
        )

        # Should be skipped (path is None)
        assert path2 is None
        assert entry2 == entry1  # Returns existing entry

    def test_refetch_restores_xml_removed_after_archiving(self, tmp_path: Path):
        saved, _, entry = save_pmc_article("PMC123", self.COMPLETE_XML, tmp_path)
        assert saved is not None
        write_manifest(tmp_path, {"PMC123": entry})
        saved.unlink()
        restored, _, _ = save_pmc_article(
            "PMC123",
            self.COMPLETE_XML,
            tmp_path,
            existing_manifest=read_manifest(tmp_path),
        )
        assert restored == saved
        assert saved.read_text() == self.COMPLETE_XML

    def test_duplicate_with_different_content_saves(self, tmp_path: Path):
        """Same PMCID with different content is saved."""
        # First save
        path1, _, entry1 = save_pmc_article(
            "PMC12345",
            self.COMPLETE_XML,
            tmp_path,
        )

        manifest = {"PMC12345": entry1}

        # Second save with different content
        modified_xml = self.COMPLETE_XML.replace("Test Title", "Modified Title")
        path2, _, entry2 = save_pmc_article(
            "PMC12345",
            modified_xml,
            tmp_path,
            existing_manifest=manifest,
        )

        # Should save (different hash)
        assert path2 is not None
        assert entry2.sha256 != entry1.sha256

    def test_manifest_entry_has_correct_fields(self, tmp_path: Path):
        """Manifest entry contains all required fields."""
        _, _, entry = save_pmc_article(
            "PMC12345",
            self.COMPLETE_XML,
            tmp_path,
        )

        assert entry.pmcid == "PMC12345"
        assert entry.filename.startswith("valid/")
        assert entry.status == "valid"
        assert entry.has_title is True
        assert entry.has_abstract is True
        assert entry.has_body is True
        assert entry.body_chars > 0
        assert entry.saved_at  # Non-empty timestamp
        assert len(entry.sha256) == 64  # SHA256 hex length

    def test_custom_validator(self, tmp_path: Path):
        """Custom validator is used when provided."""
        # Use very low threshold so INCOMPLETE_XML passes
        validator = JATSValidator(body_min_chars=5)

        path, result, entry = save_pmc_article(
            "PMC12345",
            self.INCOMPLETE_XML,
            tmp_path,
            validator=validator,
        )

        # With low threshold, only missing abstract makes it incomplete
        assert path is not None
        # Still incomplete due to missing abstract
        assert result.has_abstract is False


class TestFetchPmc:
    """Integration tests for fetch_pmc() function."""

    # Complete JATS for mocked responses (body must be >1000 chars)
    VALID_JATS = """<?xml version="1.0"?>
<article>
<front><article-meta>
<article-id pub-id-type="pmcid">PMC12345</article-id>
<title-group><article-title>Test Article</article-title></title-group>
<abstract><p>Test abstract content.</p></abstract>
</article-meta></front>
<body>
<p>This is body content that needs to be long enough to pass validation.
We need at least 1000 characters of body content for the default threshold.
Adding more text to ensure we reach that minimum requirement here.
Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod
tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim
veniam quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea
commodo consequat. Duis aute irure dolor in reprehenderit in voluptate
velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint
occaecat cupidatat non proident sunt in culpa qui officia deserunt
mollit anim id est laborum. More content to reach the threshold.
Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium
doloremque laudantium totam rem aperiam eaque ipsa quae ab illo inventore
veritatis et quasi architecto beatae vitae dicta sunt explicabo. Nemo enim
ipsam voluptatem quia voluptas sit aspernatur aut odit aut fugit sed quia
consequuntur magni dolores eos qui ratione voluptatem sequi nesciunt.</p>
</body>
</article>"""

    # Truly incomplete: no title, no abstract, body < 800 chars
    INCOMPLETE_JATS = """<?xml version="1.0"?>
<article>
<front><article-meta>
<article-id pub-id-type="pmcid">PMC67890</article-id>
<title-group><article-title></article-title></title-group>
</article-meta></front>
<body><p>Short body.</p></body>
</article>"""

    def test_fetch_pmc_requires_email(self, tmp_path: Path):
        """fetch_pmc raises ValueError if email not provided."""
        with pytest.raises(ValueError, match="Email is required"):
            fetch_pmc(query="test", email="", output_dir=tmp_path)

    def test_fetch_pmc_requires_config_or_query(self, tmp_path: Path):
        """fetch_pmc raises ValueError if neither config nor query."""
        with pytest.raises(ValueError, match="Either config or query"):
            fetch_pmc(email="test@example.com", output_dir=tmp_path)

    def test_fetch_pmc_with_query(self, tmp_path: Path):
        """fetch_pmc works with raw query string."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345", "67890"], 2
        mock_client.get_pmcids.return_value = {"12345": "PMC12345"}
        mock_client.fetch_pmc_xml.return_value = self.VALID_JATS
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="hlavacek ws[au]",
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["pmids_found"] == 2
        assert stats["pmcids_available"] == 1
        assert stats["fetched"] == 1
        assert stats["valid"] == 1
        assert stats["errors"] == 0

        # Check file was saved
        assert (tmp_path / "valid" / "PMC12345.xml").exists()
        # Check manifest was written
        assert (tmp_path / "manifest.json").exists()

    def test_fetch_pmc_with_search_config(self, tmp_path: Path):
        """fetch_pmc works with SearchConfig."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345"], 1
        mock_client.get_pmcids.return_value = {"12345": "PMC12345"}
        mock_client.fetch_pmc_xml.return_value = self.VALID_JATS
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        config = SearchConfig(author="hlavacek ws", max_results_per_source=1)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                config=config,
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["pmids_found"] == 1
        assert stats["query"] == "hlavacek ws[au]"
        # Verify the client was called with correct query
        mock_client.search_pubmed.assert_called_once_with("hlavacek ws[au]", 1)

    def test_fetch_pmc_handles_no_results(self, tmp_path: Path):
        """fetch_pmc handles empty search results gracefully."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = [], 0
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="nonexistent search query xyz123",
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["pmids_found"] == 0
        assert stats["pmcids_available"] == 0
        assert stats["fetched"] == 0

    def test_changing_limit_starts_a_new_checkpoint(self, tmp_path: Path):
        from text_fetch.checkpoint import FetchCheckpoint, get_checkpoint_path

        checkpoint = FetchCheckpoint.create({"query": "optics"}, "pmc", 5, tmp_path)
        checkpoint.mark_complete("PMC2")
        checkpoint.save(get_checkpoint_path(tmp_path, "pmc"))
        with patch("text_fetch.ncbi.NCBIClient") as factory:
            client = factory.return_value.__enter__.return_value
            client.search_pubmed.return_value = (["1"], 5)
            client.get_pmcids.return_value = {"1": "PMC1"}
            client.fetch_pmc_xml.return_value = self.VALID_JATS
            stats = fetch_pmc(
                query="optics",
                email="test@example.com",
                output_dir=tmp_path,
                max_results=1,
                resume=True,
            )
        assert stats["resumed_from"] == 0
        assert stats["fetched"] == 1

    def test_fetch_pmc_handles_no_pmcids(self, tmp_path: Path):
        """fetch_pmc handles case where no PMCIDs available."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345", "67890"], 2
        mock_client.get_pmcids.return_value = {}  # No PMC full-text
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="test query",
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["pmids_found"] == 2
        assert stats["pmcids_available"] == 0
        assert stats["fetched"] == 0

    def test_fetch_pmc_skips_unavailable_full_text(self, tmp_path: Path):
        """A missing article is skipped and stays eligible for a later update."""
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "corpus")
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345"], 1
        mock_client.get_pmcids.return_value = {"12345": "PMC12345"}
        mock_client.fetch_pmc_xml.return_value = None
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="test query",
                email="test@example.com",
                workspace=ws,
            )

        assert stats["pmcids_available"] == 1
        assert stats["fetched"] == 0
        assert stats["skipped"] == 1
        assert stats["errors"] == 0
        assert Workspace.load(ws.path).get_source_record("pmc") is None

    def test_fetch_pmc_sorts_valid_incomplete(self, tmp_path: Path):
        """fetch_pmc sorts articles into valid/incomplete folders."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345", "67890"], 2
        mock_client.get_pmcids.return_value = {
            "12345": "PMC12345",
            "67890": "PMC67890",
        }
        # Return different XML for each PMCID
        mock_client.fetch_pmc_xml.side_effect = [
            self.VALID_JATS,
            self.INCOMPLETE_JATS,
        ]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="test query",
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["fetched"] == 2
        assert stats["valid"] == 1
        assert stats["incomplete"] == 1

        assert (tmp_path / "valid" / "PMC12345.xml").exists()
        assert (tmp_path / "incomplete" / "PMC67890.xml").exists()

    def test_fetch_pmc_skips_duplicates(self, tmp_path: Path):
        """fetch_pmc skips articles already in manifest."""
        # Pre-populate manifest
        existing_entry = ManifestEntry(
            pmcid="PMC12345",
            filename="valid/PMC12345.xml",
            status="valid",
            has_title=True,
            has_abstract=True,
            has_body=True,
            body_chars=1500,
            saved_at="2025-01-21T12:00:00Z",
            sha256=compute_sha256(self.VALID_JATS),
        )
        write_manifest(tmp_path, {"PMC12345": existing_entry})
        # Also create the file
        (tmp_path / "valid").mkdir(parents=True, exist_ok=True)
        (tmp_path / "valid" / "PMC12345.xml").write_text(self.VALID_JATS)

        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345"], 1
        mock_client.get_pmcids.return_value = {"12345": "PMC12345"}
        mock_client.fetch_pmc_xml.return_value = self.VALID_JATS
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            stats = fetch_pmc(
                query="test query",
                email="test@example.com",
                output_dir=tmp_path,
            )

        assert stats["fetched"] == 0
        assert stats["skipped"] == 1

    def test_fetch_pmc_progress_callback(self, tmp_path: Path):
        """fetch_pmc calls progress_callback during fetch."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345", "67890"], 2
        mock_client.get_pmcids.return_value = {
            "12345": "PMC12345",
            "67890": "PMC67890",
        }
        mock_client.fetch_pmc_xml.return_value = self.VALID_JATS
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        progress_calls = []

        def track_progress(pmcid: str, current: int, total: int) -> None:
            progress_calls.append((pmcid, current, total))

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            fetch_pmc(
                query="test query",
                email="test@example.com",
                output_dir=tmp_path,
                progress_callback=track_progress,
            )

        assert len(progress_calls) == 2
        assert progress_calls[0][2] == 2  # total
        assert progress_calls[1][2] == 2

    def test_fetch_pmc_manifest_has_metadata(self, tmp_path: Path):
        """fetch_pmc writes query to manifest metadata."""
        mock_client = MagicMock()
        mock_client.search_pubmed.return_value = ["12345"], 1
        mock_client.get_pmcids.return_value = {"12345": "PMC12345"}
        mock_client.fetch_pmc_xml.return_value = self.VALID_JATS
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch("text_fetch.ncbi.NCBIClient", return_value=mock_client):
            fetch_pmc(
                query="hlavacek ws[au]",
                email="test@example.com",
                output_dir=tmp_path,
            )

        manifest_data = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest_data["metadata"]["query"] == "hlavacek ws[au]"

    def test_fetch_pmc_end_to_end_live_response_shapes(
        self, tmp_path: Path, requests_mock, monkeypatch
    ):
        """PubMed hits are converted, downloaded and saved (#1).

        Uses the real NCBIClient against mocked endpoints whose payloads match
        the live APIs: esearch returns string PMIDs and a string count, and the
        ID converter returns integer PMIDs with a requested-id echo.
        """
        monkeypatch.setattr("time.sleep", lambda _s: None)
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            json={
                "result": {
                    uid: {"pubtype": ["Journal Article"]} for uid in ["111", "333"]
                }
            },
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            json={"esearchresult": {"count": "3", "idlist": ["111", "222", "333"]}},
        )
        requests_mock.get(
            "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
            json={
                "status": "ok",
                "records": [
                    {"pmcid": "PMC1111", "pmid": 111, "requested-id": "111"},
                    {"pmid": 222, "requested-id": "222"},  # no PMC full text
                    {"pmcid": "PMC3333", "pmid": 333, "requested-id": "333"},
                ],
            },
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=self.VALID_JATS,
        )

        stats = fetch_pmc(
            query="hlavacek ws[au]",
            email="user@example.com",
            output_dir=tmp_path,
        )

        assert stats["pmids_found"] == 3
        assert stats["pmcids_available"] == 2
        assert stats["fetched"] == 2
        assert stats["errors"] == 0
        assert sorted(p.name for p in (tmp_path / "valid").iterdir()) == [
            "PMC1111.xml",
            "PMC3333.xml",
        ]
        efetch_ids = [
            r.qs["id"] for r in requests_mock.request_history if "efetch" in r.url
        ]
        assert efetch_ids == [["1111"], ["3333"]]
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        pmcids = sorted(e["pmcid"] for e in manifest["articles"])
        assert pmcids == ["PMC1111", "PMC3333"]


class _Interrupted(BaseException):
    """Stands in for Ctrl-C partway through a fetch."""


class TestFetchPmcResume:
    """--resume skips finished papers and retries only the others (#19)."""

    VALID_JATS = TestFetchPmc.VALID_JATS

    def _client(self, factory: MagicMock, count: int, fail: dict) -> MagicMock:
        """Set up a mocked NCBIClient serving PMC1..PMC<count>.

        ``fail`` maps a PMCID to the exception its download raises.
        """
        client: MagicMock = factory.return_value.__enter__.return_value
        client.reset_mock()
        pmids = [str(n) for n in range(1, count + 1)]
        client.search_pubmed.return_value = (pmids, count)
        client.get_pmcids.return_value = {pmid: f"PMC{pmid}" for pmid in pmids}

        def fetch_pmc_xml(pmcid: str, **kwargs: object) -> str:
            if pmcid in fail:
                raise fail[pmcid]
            return self.VALID_JATS

        client.fetch_pmc_xml.side_effect = fetch_pmc_xml
        return client

    @staticmethod
    def _downloads(client: MagicMock) -> list[str]:
        return [c.args[0] for c in client.fetch_pmc_xml.call_args_list]

    def test_failed_papers_are_retried_on_resume(self, tmp_path: Path) -> None:
        """5 papers, 2 fail: the resume downloads only those 2, then cleans up."""
        with patch("text_fetch.ncbi.NCBIClient") as factory:
            error = RuntimeError("HTTP 500")
            self._client(factory, 5, {"PMC4": error, "PMC5": error})
            first = fetch_pmc(query="optics", email="a@b.org", output_dir=tmp_path)

            client = self._client(factory, 5, {})
            second = fetch_pmc(
                query="optics", email="a@b.org", output_dir=tmp_path, resume=True
            )

        assert (first["fetched"], first["errors"]) == (3, 2)
        assert second["resumed_from"] == 3
        assert self._downloads(client) == ["PMC4", "PMC5"]
        assert (second["fetched"], second["errors"]) == (2, 0)
        assert not list(tmp_path.glob(".text-fetch/checkpoint*.json"))

    def test_rerun_with_nothing_new_clears_the_checkpoint(self, tmp_path: Path) -> None:
        """A run that finds every paper already saved leaves no checkpoint."""
        with patch("text_fetch.ncbi.NCBIClient") as factory:
            self._client(factory, 2, {})
            fetch_pmc(query="optics", email="a@b.org", output_dir=tmp_path)
            self._client(factory, 2, {})
            second = fetch_pmc(query="optics", email="a@b.org", output_dir=tmp_path)

        assert (second["fetched"], second["skipped"]) == (0, 2)
        assert not list(tmp_path.glob(".text-fetch/checkpoint*.json"))

    def test_other_sources_leave_the_checkpoint_alone(
        self, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """An interrupted PMC fetch resumes after a Europe PMC fetch in between.

        Both write to the same workspace, and the Europe PMC fetch finishes.
        """
        from text_fetch.checkpoint import FetchCheckpoint
        from text_fetch.europepmc import fetch_europepmc
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        # Save after every paper, so the interruption keeps the first two
        monkeypatch.setattr(FetchCheckpoint, "should_save", lambda self: True)
        with patch("text_fetch.ncbi.NCBIClient") as factory:
            self._client(factory, 3, {"PMC3": _Interrupted()})
            with pytest.raises(_Interrupted):
                fetch_pmc(query="optics", email="a@b.org", workspace=ws)

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={
                "hitCount": 1,
                "resultList": {
                    "result": [{"id": "9", "source": "MED", "pmcid": "PMC9"}]
                },
            },
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=self.VALID_JATS,
        )
        europepmc = fetch_europepmc(query="x", workspace=ws, email="a@b.org")

        with patch("text_fetch.ncbi.NCBIClient") as factory:
            client = self._client(factory, 3, {})
            stats = fetch_pmc(
                query="optics", email="a@b.org", workspace=ws, resume=True
            )

        assert europepmc["fetched"] == 1
        assert stats["resumed_from"] == 2
        assert self._downloads(client) == ["PMC3"]


class TestFetchPmcUpdate:
    """--update doesn't filter PubMed by date (#21).

    Full text often reaches PMC months after the publication date, which is
    all PubMed can filter on. The update searches without a date instead,
    and skips the papers already in the workspace before downloading.
    """

    VALID_JATS = TestFetchPmc.VALID_JATS

    def test_update_skips_saved_papers_instead_of_filtering_by_date(
        self, tmp_path: Path, set_update_date
    ) -> None:
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "pmc", "2025-06-01")
        # One saved as valid, one as incomplete
        ws.add_file(self.VALID_JATS, None, "pmc", "search_001", True, "PMC1.xml")
        ws.add_file(self.VALID_JATS, None, "pmc", "search_001", False, "PMC2.xml")

        with patch("text_fetch.ncbi.NCBIClient") as factory:
            client = factory.return_value.__enter__.return_value
            client.search_pubmed.return_value = (["1", "2", "3"], 3)
            client.get_pmcids.return_value = {n: f"PMC{n}" for n in "123"}
            client.fetch_pmc_xml.return_value = self.VALID_JATS
            stats = fetch_pmc(
                query="smith j[au]",
                email="a@b.org",
                workspace=ws,
                update=True,
            )

        client.search_pubmed.assert_called_once_with("smith j[au]", 0)
        assert stats["query"] == "smith j[au]"
        downloads = [c.args[0] for c in client.fetch_pmc_xml.call_args_list]
        assert downloads == ["PMC3"]
        assert (stats["fetched"], stats["skipped"]) == (1, 2)
        assert stats["errors"] == 0
        assert (ws.path / "valid" / "PMC3.xml").exists()
