"""Tests for unified multi-source fetch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from text_fetch.fetch import (
    ExpansionPlan,
    _fetch_from_source,
    _wrap_callback,
    _write_unified_manifest,
    deduplicate_by_doi,
    unified_fetch,
)
from text_fetch.query import SearchConfig, SearchConfigError, SourceOptions


class TestSearchConfigMultiSource:
    """Tests for multi-source SearchConfig extensions."""

    def test_from_dict_with_sources(self) -> None:
        """Loads sources from dict."""
        data = {
            "author": "test",
            "sources": ["pmc", "europepmc"],
            "max_results_per_source": 50,
        }
        config = SearchConfig.from_dict(data)

        assert config.sources == ["pmc", "europepmc"]
        assert config.max_results_per_source == 50

    def test_from_dict_with_source_options(self) -> None:
        """Loads source-specific options."""
        data = {
            "author": "test",
            "sources": ["arxiv", "biorxiv"],
            "source_options": {
                "arxiv": {"categories": ["q-bio.MN", "q-bio.QM"]},
                "biorxiv": {"categories": ["systems_biology"]},
            },
        }
        config = SearchConfig.from_dict(data)

        assert "arxiv" in config.source_options
        arxiv_opts = config.source_options["arxiv"]
        assert arxiv_opts.categories == ["q-bio.MN", "q-bio.QM"]
        biorxiv_opts = config.source_options["biorxiv"]
        assert biorxiv_opts.categories == ["systems_biology"]

    def test_from_dict_defaults(self) -> None:
        """Uses default values when not specified."""
        data = {"author": "test"}
        config = SearchConfig.from_dict(data)

        assert config.sources == []
        assert config.source_options == {}
        assert config.max_results_per_source == 0
        assert config.open_access_only is True
        assert config.deduplicate_by_doi is True

    @pytest.mark.parametrize("value", [-1, True, "10", 1.5])
    @pytest.mark.parametrize("field", ["max_results_per_source", "max_results"])
    def test_invalid_config_limit(self, value, field) -> None:
        data = {field: value}
        if field == "max_results":
            data = {"source_options": {"arxiv": data}}
        with pytest.raises(SearchConfigError, match=field):
            SearchConfig.from_dict(data)

    def test_to_europepmc_query(self) -> None:
        """Generates Europe PMC query."""
        config = SearchConfig(
            author="hlavacek ws",
            keywords=["systems biology"],
            open_access_only=True,
        )
        query = config.to_europepmc_query()

        assert 'AUTH:"hlavacek ws"' in query
        assert "OPEN_ACCESS:Y" in query

    def test_to_biorxiv_params(self) -> None:
        """Generates bioRxiv params."""
        config = SearchConfig(
            max_results_per_source=50,
            source_options={
                "biorxiv": SourceOptions(categories=["systems_biology"]),
            },
        )
        params = config.to_biorxiv_params("biorxiv")

        assert params["max_results"] == 50
        assert params["category"] == "systems_biology"

    def test_to_biorxiv_params_override_max_results(self) -> None:
        """Source-specific max_results overrides global."""
        config = SearchConfig(
            max_results_per_source=100,
            source_options={
                "biorxiv": SourceOptions(max_results=25),
            },
        )
        params = config.to_biorxiv_params("biorxiv")

        assert params["max_results"] == 25

    def test_to_chemrxiv_params(self) -> None:
        """Generates ChemRxiv params."""
        config = SearchConfig(
            keywords=["catalysis", "organic"],
            max_results_per_source=50,
        )
        params = config.to_chemrxiv_params()

        assert params["max_results"] == 50
        assert params["term"] == "catalysis organic"

    def test_to_dict_round_trip(self) -> None:
        """Config survives round-trip through dict."""
        config = SearchConfig(
            name="test_corpus",
            author="test",
            sources=["pmc", "europepmc"],
            max_results_per_source=100,
            deduplicate_by_doi=True,
        )
        data = config.to_dict()
        restored = SearchConfig.from_dict(data)

        assert restored.max_results_per_source == 100
        assert restored.name == config.name
        assert restored.sources == config.sources

    def test_to_dict_includes_source_options(self) -> None:
        """to_dict includes source_options."""
        config = SearchConfig(
            author="test",
            source_options={
                "arxiv": SourceOptions(categories=["q-bio.MN"]),
            },
        )
        data = config.to_dict()

        assert "source_options" in data
        assert "arxiv" in data["source_options"]
        assert data["source_options"]["arxiv"]["categories"] == ["q-bio.MN"]

    def test_date_iso_conversion(self) -> None:
        """Converts date format correctly."""
        from text_fetch.query import DateRange

        config = SearchConfig(
            author="test",
            date_range=DateRange(start="2020/01/01", end="2024/12/31"),
        )

        assert config._date_iso("start") == "2020-01-01"
        assert config._date_iso("end") == "2024-12-31"

    def test_str_includes_sources(self) -> None:
        """String representation includes sources."""
        config = SearchConfig(
            name="test",
            author="test",
            sources=["pmc", "europepmc"],
        )
        s = str(config)

        assert "name='test'" in s
        assert "sources=" in s


class TestSourceOptions:
    """Tests for SourceOptions dataclass."""

    def test_from_dict(self) -> None:
        """Creates from dict."""
        data = {
            "categories": ["q-bio.MN"],
            "extra_keywords": ["modeling"],
            "max_results": 50,
        }
        opts = SourceOptions.from_dict(data)

        assert opts.categories == ["q-bio.MN"]
        assert opts.extra_keywords == ["modeling"]
        assert opts.max_results == 50

    def test_to_dict(self) -> None:
        """Converts to dict."""
        opts = SourceOptions(
            categories=["q-bio.MN"],
            max_results=50,
        )
        data = opts.to_dict()

        assert data["categories"] == ["q-bio.MN"]
        assert data["max_results"] == 50
        assert "extra_keywords" not in data  # Empty list not included

    def test_defaults(self) -> None:
        """Has sensible defaults."""
        opts = SourceOptions()

        assert opts.categories == []
        assert opts.extra_keywords == []
        assert opts.max_results is None


class TestDeduplication:
    """Tests for DOI-based deduplication."""

    def test_deduplicate_removes_duplicates(self, tmp_path: Path) -> None:
        """Removes duplicate DOIs across sources."""
        # Create test structure
        pmc_dir = tmp_path / "pmc" / "valid"
        pmc_dir.mkdir(parents=True)
        europepmc_dir = tmp_path / "europepmc" / "valid"
        europepmc_dir.mkdir(parents=True)

        # Same DOI in both sources
        xml_template = """<?xml version="1.0"?>
        <article>
            <front>
                <article-meta>
                    <article-id pub-id-type="doi">{doi}</article-id>
                </article-meta>
            </front>
        </article>"""

        (pmc_dir / "PMC123.xml").write_text(xml_template.format(doi="10.1234/test"))
        (europepmc_dir / "PMC456.xml").write_text(
            xml_template.format(doi="10.1234/test")
        )

        # Different DOI in europepmc
        (europepmc_dir / "PMC789.xml").write_text(
            xml_template.format(doi="10.5678/other")
        )

        result = deduplicate_by_doi(tmp_path)

        assert result["removed"] == 1  # One duplicate removed
        assert "10.1234/test" in result["unique_dois"]
        assert "10.5678/other" in result["unique_dois"]
        # Filename is now prefixed with source and subdir
        assert (tmp_path / "_duplicates" / "europepmc_valid_PMC456.xml").exists()

    @pytest.mark.usefixtures("windows_rename")
    def test_rerun_replaces_an_earlier_duplicate(self, tmp_path: Path) -> None:
        """A duplicate is moved even if _duplicates holds one from a past run."""
        article = (
            '<article><front><article-meta><article-id pub-id-type="doi">'
            "10.1234/test</article-id></article-meta></front></article>"
        )
        for source in ("pmc", "europepmc"):
            saved = tmp_path / source / "valid" / "PMC1.xml"
            saved.parent.mkdir(parents=True)
            saved.write_text(article)
        earlier = tmp_path / "_duplicates" / "europepmc_valid_PMC1.xml"
        earlier.parent.mkdir()
        earlier.write_text("<article/>")

        result = deduplicate_by_doi(tmp_path)

        assert result["removed"] == 1
        assert not (tmp_path / "europepmc" / "valid" / "PMC1.xml").exists()
        assert earlier.read_text() == article

    def test_keeps_pmc_over_others(self, tmp_path: Path) -> None:
        """PMC articles take priority over others."""
        # Create test structure with same DOI
        pmc_dir = tmp_path / "pmc" / "valid"
        pmc_dir.mkdir(parents=True)
        arxiv_dir = tmp_path / "arxiv" / "valid"
        arxiv_dir.mkdir(parents=True)

        xml_template = """<?xml version="1.0"?>
        <article>
            <front><article-meta>
                <article-id pub-id-type="doi">{doi}</article-id>
            </article-meta></front>
        </article>"""

        (pmc_dir / "PMC123.xml").write_text(xml_template.format(doi="10.1234/test"))
        (arxiv_dir / "arxiv_123.xml").write_text(
            xml_template.format(doi="10.1234/test")
        )

        result = deduplicate_by_doi(tmp_path)

        # arXiv version should be removed (PMC has priority)
        assert result["removed"] == 1
        # Filename is now prefixed with source and subdir
        assert (tmp_path / "_duplicates" / "arxiv_valid_arxiv_123.xml").exists()
        assert (pmc_dir / "PMC123.xml").exists()

    def test_no_duplicates(self, tmp_path: Path) -> None:
        """Handles case with no duplicates."""
        pmc_dir = tmp_path / "pmc" / "valid"
        pmc_dir.mkdir(parents=True)

        xml_template = """<?xml version="1.0"?>
        <article>
            <front><article-meta>
                <article-id pub-id-type="doi">{doi}</article-id>
            </article-meta></front>
        </article>"""

        (pmc_dir / "PMC123.xml").write_text(xml_template.format(doi="10.1234/unique1"))
        (pmc_dir / "PMC456.xml").write_text(xml_template.format(doi="10.1234/unique2"))

        result = deduplicate_by_doi(tmp_path)

        assert result["removed"] == 0
        assert len(result["unique_dois"]) == 2

    def test_empty_directory(self, tmp_path: Path) -> None:
        """Handles empty directory."""
        result = deduplicate_by_doi(tmp_path)

        assert result["removed"] == 0
        assert result["unique_dois"] == []

    def test_case_insensitive_doi(self, tmp_path: Path) -> None:
        """DOI comparison is case-insensitive."""
        pmc_dir = tmp_path / "pmc" / "valid"
        pmc_dir.mkdir(parents=True)
        europepmc_dir = tmp_path / "europepmc" / "valid"
        europepmc_dir.mkdir(parents=True)

        xml_template = """<?xml version="1.0"?>
        <article>
            <front><article-meta>
                <article-id pub-id-type="doi">{doi}</article-id>
            </article-meta></front>
        </article>"""

        # Same DOI with different case
        (pmc_dir / "PMC123.xml").write_text(xml_template.format(doi="10.1234/TEST"))
        (europepmc_dir / "PMC456.xml").write_text(
            xml_template.format(doi="10.1234/test")
        )

        result = deduplicate_by_doi(tmp_path)

        # Check that duplicate was removed
        assert result["removed"] == 1
        assert (tmp_path / "_duplicates").exists()


class TestUnifiedFetchHelpers:
    """Tests for unified fetch helper functions."""

    def test_wrap_callback_none(self) -> None:
        """Returns None for None callback."""
        result = _wrap_callback(None, "pmc")
        assert result is None

    def test_wrap_callback_adds_source(self) -> None:
        """Wrapped callback adds source parameter."""
        calls: list[tuple[str, str, int, int]] = []

        def cb(source: str, article_id: str, current: int, total: int) -> None:
            calls.append((source, article_id, current, total))

        wrapped = _wrap_callback(cb, "europepmc")
        assert wrapped is not None

        wrapped("PMC123", 1, 10)

        assert len(calls) == 1
        assert calls[0] == ("europepmc", "PMC123", 1, 10)


class TestUnifiedFetch:
    """Tests for unified_fetch orchestrator."""

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_fetches_from_single_source(
        self,
        mock_write_manifest: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Fetches from single PMC source."""
        mock_fetch_source.return_value = {
            "fetched": 5,
            "valid": 3,
            "incomplete": 2,
            "errors": 0,
        }

        config = SearchConfig(author="test", sources=["pmc"])

        result = unified_fetch(
            config,
            output_dir=tmp_path,
            email="test@example.com",
        )

        assert result["total_fetched"] == 5
        assert result["per_source"]["pmc"]["valid"] == 3
        mock_fetch_source.assert_called_once()

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_fetches_from_multiple_sources(
        self,
        mock_write_manifest: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Fetches from multiple sources."""
        mock_fetch_source.side_effect = [
            {"fetched": 5, "valid": 3, "incomplete": 2, "errors": 0},
            {"fetched": 10, "valid": 8, "incomplete": 2, "errors": 0},
        ]

        config = SearchConfig(
            author="test",
            sources=["pmc", "europepmc"],
        )

        result = unified_fetch(
            config,
            output_dir=tmp_path,
            email="test@example.com",
        )

        assert result["total_fetched"] == 15
        assert "pmc" in result["per_source"]
        assert "europepmc" in result["per_source"]
        assert mock_fetch_source.call_count == 2

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_handles_source_error(
        self,
        mock_write_manifest: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Continues after source failure."""
        mock_fetch_source.side_effect = [
            Exception("API error"),
            {"fetched": 10, "valid": 8, "incomplete": 2, "errors": 0},
        ]

        config = SearchConfig(
            author="test",
            sources=["pmc", "europepmc"],
        )

        result = unified_fetch(
            config,
            output_dir=tmp_path,
            email="test@example.com",
        )

        assert result["total_errors"] >= 1
        assert "error" in result["per_source"]["pmc"]
        assert result["per_source"]["europepmc"]["valid"] == 8

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch.deduplicate_by_doi")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_deduplication_runs(
        self,
        mock_write_manifest: MagicMock,
        mock_dedup: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Deduplication is called when enabled."""
        mock_fetch_source.return_value = {
            "fetched": 5,
            "valid": 5,
            "incomplete": 0,
            "errors": 0,
        }
        mock_dedup.return_value = {"removed": 1, "unique_dois": ["10.1234/test"]}

        config = SearchConfig(
            author="test",
            sources=["pmc"],
            deduplicate_by_doi=True,
        )

        result = unified_fetch(config, output_dir=tmp_path, email="test@example.com")

        mock_dedup.assert_called_once_with(tmp_path)
        assert result["duplicates_removed"] == 1

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch.deduplicate_by_doi")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_skips_deduplication_when_disabled(
        self,
        mock_write_manifest: MagicMock,
        mock_dedup: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Skips deduplication when disabled."""
        mock_fetch_source.return_value = {
            "fetched": 5,
            "valid": 5,
            "incomplete": 0,
            "errors": 0,
        }

        config = SearchConfig(
            author="test",
            sources=["pmc"],
            deduplicate_by_doi=False,
        )

        unified_fetch(config, output_dir=tmp_path, email="test@example.com")

        mock_dedup.assert_not_called()

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_uses_default_pmc_source(
        self,
        mock_write_manifest: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Defaults to PMC if no sources specified."""
        mock_fetch_source.return_value = {
            "fetched": 5,
            "valid": 5,
            "incomplete": 0,
            "errors": 0,
        }

        config = SearchConfig(author="test", sources=[])

        result = unified_fetch(config, output_dir=tmp_path, email="test@example.com")

        assert result["sources"] == ["pmc"]

    @patch("text_fetch.fetch._fetch_from_source")
    @patch("text_fetch.fetch._write_unified_manifest")
    def test_creates_output_directory(
        self,
        mock_write_manifest: MagicMock,
        mock_fetch_source: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Creates output directory if it doesn't exist."""
        mock_fetch_source.return_value = {
            "fetched": 0,
            "valid": 0,
            "incomplete": 0,
            "errors": 0,
        }

        config = SearchConfig(author="test", sources=["pmc"])
        output_dir = tmp_path / "new_dir" / "nested"

        unified_fetch(config, output_dir=output_dir, email="test@example.com")

        assert output_dir.exists()


class TestFetchFromSource:
    """Tests for _fetch_from_source dispatch."""

    @patch("text_fetch.pmc.fetch_pmc")
    def test_dispatches_to_pmc(self, mock_fetch: MagicMock, tmp_path: Path) -> None:
        """Routes to fetch_pmc for 'pmc' source."""
        mock_fetch.return_value = {"fetched": 5}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "pmc",
            config,
            tmp_path,
            workspace=None,
            email="test@example.com",
            api_key=None,
            grobid_url=None,
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_dispatches_to_europepmc(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        """Routes to fetch_europepmc with the NCBI email and API key (#17)."""
        mock_fetch.return_value = {"fetched": 10}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "europepmc",
            config,
            tmp_path,
            workspace=None,
            email="user@example.com",
            api_key="KEY",
            grobid_url=None,
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()
        assert mock_fetch.call_args.kwargs["email"] == "user@example.com"
        assert mock_fetch.call_args.kwargs["api_key"] == "KEY"

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_europepmc_requires_email(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        """Without an email every download would be skipped, so it's an error."""
        config = SearchConfig(author="test")

        with pytest.raises(ValueError, match="email"):
            _fetch_from_source(
                "europepmc",
                config,
                tmp_path,
                workspace=None,
                email=None,
                api_key=None,
                grobid_url=None,
                verbose=False,
                progress_callback=None,
            )

        mock_fetch.assert_not_called()

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_dispatches_to_biorxiv(self, mock_fetch: MagicMock, tmp_path: Path) -> None:
        """Routes to fetch_biorxiv for 'biorxiv' source."""
        mock_fetch.return_value = {"fetched": 5}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "biorxiv",
            config,
            tmp_path,
            workspace=None,
            email=None,
            api_key=None,
            grobid_url=None,
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()

    @patch("text_fetch.biorxiv.fetch_medrxiv")
    def test_dispatches_to_medrxiv(self, mock_fetch: MagicMock, tmp_path: Path) -> None:
        """Routes to fetch_medrxiv for 'medrxiv' source."""
        mock_fetch.return_value = {"fetched": 5}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "medrxiv",
            config,
            tmp_path,
            workspace=None,
            email=None,
            api_key=None,
            grobid_url=None,
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()

    @patch("text_fetch.arxiv.fetch_arxiv")
    def test_dispatches_to_arxiv(self, mock_fetch: MagicMock, tmp_path: Path) -> None:
        """Routes to fetch_arxiv for 'arxiv' source."""
        mock_fetch.return_value = {"fetched": 5}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "arxiv",
            config,
            tmp_path,
            workspace=None,
            email=None,
            api_key=None,
            grobid_url="http://localhost:8070",
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()

    def test_arxiv_requires_grobid(self, tmp_path: Path) -> None:
        """arXiv source requires GROBID URL."""
        config = SearchConfig(author="test")

        with pytest.raises(ValueError, match="GROBID"):
            _fetch_from_source(
                "arxiv",
                config,
                tmp_path,
                workspace=None,
                email=None,
                api_key=None,
                grobid_url=None,
                verbose=False,
                progress_callback=None,
            )

    @patch("text_fetch.chemrxiv.fetch_chemrxiv")
    def test_dispatches_to_chemrxiv(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        """Routes to fetch_chemrxiv for 'chemrxiv' source."""
        mock_fetch.return_value = {"fetched": 5}

        config = SearchConfig(author="test")
        _fetch_from_source(
            "chemrxiv",
            config,
            tmp_path,
            workspace=None,
            email=None,
            api_key=None,
            grobid_url="http://localhost:8070",
            verbose=False,
            progress_callback=None,
        )

        mock_fetch.assert_called_once()

    def test_chemrxiv_requires_grobid(self, tmp_path: Path) -> None:
        """ChemRxiv source requires GROBID URL."""
        config = SearchConfig(author="test")

        with pytest.raises(ValueError, match="GROBID"):
            _fetch_from_source(
                "chemrxiv",
                config,
                tmp_path,
                workspace=None,
                email=None,
                api_key=None,
                grobid_url=None,
                verbose=False,
                progress_callback=None,
            )

    def test_raises_for_unknown_source(self, tmp_path: Path) -> None:
        """Raises ValueError for unknown source."""
        config = SearchConfig(author="test")

        with pytest.raises(ValueError, match="Unknown source"):
            _fetch_from_source(
                "unknown",
                config,
                tmp_path,
                workspace=None,
                email=None,
                api_key=None,
                grobid_url=None,
                verbose=False,
                progress_callback=None,
            )


class TestWriteUnifiedManifest:
    """Tests for _write_unified_manifest."""

    def test_writes_manifest(self, tmp_path: Path) -> None:
        """Writes manifest.json with correct structure."""
        stats: dict[str, Any] = {
            "sources": ["pmc"],
            "per_source": {"pmc": {"fetched": 5, "valid": 5}},
            "total_fetched": 5,
            "total_valid": 5,
            "total_incomplete": 0,
            "total_errors": 0,
            "duplicates_removed": 0,
            "unique_dois": [],
        }
        config = SearchConfig(author="test", sources=["pmc"])

        _write_unified_manifest(tmp_path, stats, config)

        manifest_path = tmp_path / "manifest.json"
        assert manifest_path.exists()

        manifest = json.loads(manifest_path.read_text())
        assert manifest["version"] == "1.0"
        assert "created_at" in manifest
        assert manifest["statistics"]["total_fetched"] == 5
        assert "config" in manifest

    def test_manifest_includes_per_source_stats(self, tmp_path: Path) -> None:
        """Manifest includes per-source statistics."""
        stats: dict[str, Any] = {
            "sources": ["pmc", "europepmc"],
            "per_source": {
                "pmc": {"fetched": 5, "valid": 5},
                "europepmc": {"fetched": 10, "valid": 8},
            },
            "total_fetched": 15,
            "total_valid": 13,
            "total_incomplete": 0,
            "total_errors": 0,
            "duplicates_removed": 2,
            "unique_dois": [],
        }
        config = SearchConfig(author="test", sources=["pmc", "europepmc"])

        _write_unified_manifest(tmp_path, stats, config)

        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert "pmc" in manifest["per_source"]
        assert "europepmc" in manifest["per_source"]
        assert manifest["statistics"]["duplicates_removed"] == 2


class TestExpansionPlan:
    """Tests for ExpansionPlan dataclass."""

    def test_to_json_produces_valid_json(self) -> None:
        """to_json produces valid JSON string."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="ebola.json",
            query="test query",
            sources=["europepmc"],
            seed_pmcids=["PMC123", "PMC456"],
            expanded_pmcids=["PMC789", "PMC012"],
            expansion_config={"depth": 1},
            stats={"seeds_found": 100},
        )

        json_str = plan.to_json()
        data = json.loads(json_str)

        assert data["created_at"] == "2025-01-25T12:00:00Z"
        assert data["text_fetch_version"] == "0.3.2"
        assert data["config_file"] == "ebola.json"
        assert data["query"] == "test query"
        assert data["sources"] == ["europepmc"]
        assert data["seed_pmcids"] == ["PMC123", "PMC456"]
        assert data["expanded_pmcids"] == ["PMC789", "PMC012"]
        assert data["expansion_config"]["depth"] == 1
        assert data["stats"]["seeds_found"] == 100

    def test_from_json_loads_plan(self, tmp_path: Path) -> None:
        """from_json loads plan from file."""
        data = {
            "created_at": "2025-01-25T12:00:00Z",
            "text_fetch_version": "0.3.2",
            "config_file": "test.json",
            "query": "test query",
            "sources": ["europepmc"],
            "seed_pmcids": ["PMC123"],
            "expanded_pmcids": ["PMC789"],
            "expansion_config": {"depth": 2},
            "stats": {},
        }

        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(data))

        plan = ExpansionPlan.from_json(plan_path)

        assert plan.created_at == "2025-01-25T12:00:00Z"
        assert plan.text_fetch_version == "0.3.2"
        assert plan.seed_pmcids == ["PMC123"]
        assert plan.expanded_pmcids == ["PMC789"]
        assert plan.expansion_config["depth"] == 2

    def test_save_creates_hidden_file(self, tmp_path: Path) -> None:
        """save creates .expansion_plan.json file."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC123"],
            expanded_pmcids=["PMC789"],
        )

        path = plan.save(tmp_path)

        assert path.name == ".expansion_plan.json"
        assert path.exists()
        assert path == tmp_path / ".expansion_plan.json"

        # Verify content
        loaded = json.loads(path.read_text())
        assert loaded["seed_pmcids"] == ["PMC123"]

    def test_save_creates_directory_if_needed(self, tmp_path: Path) -> None:
        """save creates parent directory if it doesn't exist."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC123"],
            expanded_pmcids=[],
        )

        nested_dir = tmp_path / "nested" / "deep"
        path = plan.save(nested_dir)

        assert path.exists()
        assert nested_dir.exists()

    def test_total_papers_deduplicates(self) -> None:
        """total_papers returns unique count."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1", "PMC2"],
            expanded_pmcids=["PMC2", "PMC3"],  # PMC2 is duplicate
        )

        # Should be 3: PMC1, PMC2, PMC3
        assert plan.total_papers == 3

    def test_total_papers_empty(self) -> None:
        """total_papers handles empty lists."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=[],
            expanded_pmcids=[],
        )

        assert plan.total_papers == 0

    def test_round_trip_json(self, tmp_path: Path) -> None:
        """Plan survives save/load round-trip."""
        original = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="ebola.json",
            query="complex query",
            sources=["europepmc"],
            seed_pmcids=["PMC1", "PMC2", "PMC3"],
            expanded_pmcids=["PMC4", "PMC5"],
            expansion_config={
                "expand_references": True,
                "expand_citations": True,
                "depth": 2,
                "max_expansion": 1000,
            },
            stats={
                "seeds_found": 50,
                "seeds_with_pmcid": 45,
            },
        )

        # Save and reload
        path = original.save(tmp_path)
        loaded = ExpansionPlan.from_json(path)

        assert loaded.created_at == original.created_at
        assert loaded.text_fetch_version == original.text_fetch_version
        assert loaded.config_file == original.config_file
        assert loaded.query == original.query
        assert loaded.sources == original.sources
        assert loaded.seed_pmcids == original.seed_pmcids
        assert loaded.expanded_pmcids == original.expanded_pmcids
        assert loaded.expansion_config == original.expansion_config
        assert loaded.stats == original.stats

    def test_from_json_normalizes_pmcids(self, tmp_path: Path) -> None:
        """Hand-edited plans with lowercase PMCIDs load in canonical form (#30)."""
        plan_path = tmp_path / ".expansion_plan.json"
        plan_path.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.2",
                    "config_file": "test.json",
                    "query": "test",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["pmc1", " PMC2"],
                    "expanded_pmcids": ["Pmc3", "4"],
                }
            )
        )

        plan = ExpansionPlan.from_json(plan_path)

        assert plan.seed_pmcids == ["PMC1", "PMC2"]
        assert plan.expanded_pmcids == ["PMC3", "PMC4"]

    def test_from_json_skips_bad_pmcid(self, tmp_path: Path) -> None:
        """A plan entry that isn't a PMC ID is skipped; the rest load (#30)."""
        plan_path = tmp_path / ".expansion_plan.json"
        plan_path.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.2",
                    "config_file": "test.json",
                    "query": "test",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["PMC1", "PMC22a"],
                    "expanded_pmcids": ["PMCPMC2", "PMC3"],
                }
            )
        )

        plan = ExpansionPlan.from_json(plan_path)

        assert plan.seed_pmcids == ["PMC1"]
        assert plan.expanded_pmcids == ["PMC3"]


class TestExpansionInvalidPmcid:
    """A malformed PMCID from Europe PMC skips one paper, not the run (#30)."""

    EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    JATS = (
        "<pmc-articleset><article><front><article-meta><title-group>"
        "<article-title>T</article-title></title-group></article-meta></front>"
        "</article></pmc-articleset>"
    )

    def _mock(self, requests_mock) -> None:
        import re
        from urllib.parse import parse_qs, urlsplit

        seeds = [
            {"id": "S1", "source": "PMC", "pmcid": "PMC1", "doi": "10.1/s1"},
            {"id": "S2", "source": "PMC", "pmcid": "PMC22a", "doi": "10.1/s2"},
            {"id": "S3", "source": "PMC", "pmcid": "pmc3", "doi": "10.1/s3"},
        ]

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            if query.upper().startswith("PMCID:"):
                wanted = (
                    query.upper()
                    .removeprefix("PMCID:(")
                    .removesuffix(")")
                    .split(" OR ")
                )
                hits = [s for s in seeds if s["pmcid"].upper() in wanted]
            else:
                hits = seeds
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        requests_mock.get(f"{self.EPMC}/search", json=search)
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={"hitCount": 0, "referenceList": {"reference": []}},
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=self.JATS,
        )

    def test_dry_run_plan_is_loadable(self, tmp_path: Path, requests_mock) -> None:
        """The saved plan holds only valid, normalized PMCIDs and loads back."""
        self._mock(requests_mock)
        config = SearchConfig(
            author="x",
            sources=["europepmc"],
            max_results_per_source=1,
            source_options={"europepmc": SourceOptions(max_results=0)},
        )

        unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
            dry_run=True,
        )

        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.seed_pmcids == ["PMC1", "PMC3"]
        assert plan.stats["seeds_with_pmcid"] == 3

    def test_seed_duplicates_reach_unified_stats(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """A seed already in the workspace is counted in duplicates_skipped."""
        from text_fetch.workspace import Workspace

        self._mock(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        ws.add_file("<article/>", "10.1/s1", "pmc", "s0", True, "PMC1.xml")
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            workspace=ws,
            email="user@example.com",
            expand_references=True,
        )

        assert stats["duplicates_skipped"] == 1

    def test_expanded_duplicates_reach_unified_stats(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """An expanded paper already in the workspace is counted too."""
        import re
        from urllib.parse import parse_qs, urlsplit

        from text_fetch.workspace import Workspace

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            if query.upper() == "PMCID:(PMC7)":
                hit = {"id": "P7", "source": "PMC", "pmcid": "PMC7", "doi": "10.1/e7"}
            else:
                hit = {"id": "S1", "source": "PMC", "pmcid": "PMC1", "doi": "10.1/s1"}
            return {"hitCount": 1, "resultList": {"result": [hit]}}

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search", json=search
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={
                "hitCount": 1,
                "referenceList": {
                    "reference": [{"id": "PMC7", "source": "PMC", "pmcid": "PMC7"}]
                },
            },
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=self.JATS,
        )
        ws = Workspace.init(tmp_path / "ws")
        ws.add_file("<article/>", "10.1/e7", "pmc", "s0", True, "PMC7.xml")
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            workspace=ws,
            email="user@example.com",
            expand_references=True,
        )

        assert stats["duplicates_skipped"] == 1
        assert stats["expansion"]["seeds_fetched"] == 1

    def test_duplicate_seed_listed_once(
        self, tmp_path: Path, requests_mock, capsys
    ) -> None:
        """PMC1 and pmc1 are one seed: one plan entry, one expansion."""
        import re

        from text_fetch.cli.fetch import _display_dry_run_report

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={
                "hitCount": 2,
                "resultList": {
                    "result": [
                        {"id": "S1", "source": "PMC", "pmcid": "PMC1"},
                        {"id": "S1b", "source": "PMC", "pmcid": "pmc1"},
                    ]
                },
            },
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={"hitCount": 0, "referenceList": {"reference": []}},
        )
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
            dry_run=True,
        )
        _display_dry_run_report(stats, str(tmp_path), True, False)

        assert "Papers to download: 1" in capsys.readouterr().out
        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.seed_pmcids == ["PMC1"]
        assert plan.stats["seeds_with_pmcid"] == 2
        # One expansion of the seed: its reference list is downloaded once
        lists = [r for r in requests_mock.request_history if "references" in r.url]
        assert len(lists) == 1

    def test_dry_run_reports_invalid_seeds(
        self, tmp_path: Path, requests_mock, capsys
    ) -> None:
        """The dry-run seed stats and report show the skipped seed."""
        from text_fetch.cli.fetch import _display_dry_run_report

        self._mock(requests_mock)
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
            dry_run=True,
        )
        _display_dry_run_report(stats, str(tmp_path), True, False)

        assert stats["seed_stats"]["invalid_pmcid"] == 1
        out = capsys.readouterr().out
        assert "Invalid PMCIDs (skipped): 1" in out
        # 3 seeds with a PMCID, one invalid, nothing expanded: 2 to download
        assert "Papers to download: 2" in out

    def test_malformed_seed_not_sent_to_citation_api(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """Only valid seeds are expanded; PMC22a's references aren't requested."""
        self._mock(requests_mock)
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
            dry_run=True,
        )

        linked = [r.url for r in requests_mock.request_history if "references" in r.url]
        assert linked
        assert not [u for u in linked if "22a" in u.lower()]

    def test_fetch_downloads_the_valid_seeds(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """The valid seeds are downloaded; the malformed one is an error."""
        self._mock(requests_mock)
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
        )

        assert stats["expansion"]["seeds_fetched"] == 2
        assert stats["total_errors"] == 1
        assert stats["duplicates_skipped"] == 0
        # Saved in the source's folder, like a fetch without expansion
        valid = tmp_path / "europepmc" / "valid"
        assert sorted(p.name for p in valid.iterdir()) == ["PMC1.xml", "PMC3.xml"]


class TestExpansionStatsPassedUp:
    """Seed and expanded duplicate counts reach the unified stats."""

    @patch("text_fetch.fetch._handle_europepmc_expansion")
    def test_duplicates_skipped_summed(
        self, mock_expansion: MagicMock, tmp_path: Path
    ) -> None:
        """duplicates_skipped = seed duplicates + expanded duplicates."""
        mock_expansion.return_value = {
            "seeds_fetched": 1,
            "seeds_duplicates_skipped": 2,
            "expanded_duplicates_skipped": 3,
            "expansion_stats": {},
        }
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config, output_dir=tmp_path, expand_references=True
        )

        assert stats["duplicates_skipped"] == 5


class TestExpansionNoValidSeeds:
    """Seeds whose PMCIDs are all invalid never turn into a full crawl (#30)."""

    def test_all_bad_seed_pmcids_fetch_nothing(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """Only the seed search is made; no unfiltered search, no files."""
        import re
        from urllib.parse import parse_qs, urlsplit

        seeds = [
            {"id": "S1", "source": "PMC", "pmcid": "PMC1a", "doi": "10.1/s1"},
            {"id": "S2", "source": "PMC", "pmcid": "PMC2 b", "doi": "10.1/s2"},
        ]
        unrelated = [{"id": "PMC900", "source": "PMC", "pmcid": "PMC900"}]

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            hits = seeds if "AUTH" in query else unrelated
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search", json=search
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={"hitCount": 0, "referenceList": {"reference": []}},
        )
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
        )

        queries = [
            parse_qs(urlsplit(r.url).query)["query"][0]
            for r in requests_mock.request_history
            if "/search" in r.url
        ]
        assert all("AUTH" in q for q in queries)
        assert not list(tmp_path.rglob("*.xml"))
        assert stats["total_fetched"] == 0
        assert stats["total_errors"] == 2


class TestUnifiedFetchWithPlan:
    """Tests for unified_fetch with expansion_plan parameter."""

    @patch("text_fetch.fetch._fetch_from_expansion_plan")
    def test_uses_plan_directly(
        self,
        mock_fetch_plan: MagicMock,
        tmp_path: Path,
    ) -> None:
        """When expansion_plan provided, uses it directly."""
        mock_fetch_plan.return_value = {
            "sources": ["europepmc"],
            "per_source": {},
            "total_fetched": 10,
            "total_valid": 10,
            "total_incomplete": 0,
            "total_errors": 0,
            "duplicates_removed": 0,
            "duplicates_skipped": 0,
            "from_plan": True,
        }

        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=["PMC2"],
        )

        result = unified_fetch(
            output_dir=tmp_path,
            email="user@example.com",
            expansion_plan=plan,
        )

        assert result["from_plan"] is True
        mock_fetch_plan.assert_called_once()

    def test_requires_config_without_plan(self, tmp_path: Path) -> None:
        """Raises error if no config and no plan."""
        with pytest.raises(ValueError, match="config is required"):
            unified_fetch(output_dir=tmp_path)

    def test_saves_in_the_europepmc_folder(self, tmp_path: Path, requests_mock) -> None:
        """A plan fetch uses the same folder as a fetch with expansion."""
        TestExpansionInvalidPmcid()._mock(requests_mock)
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=[],
        )

        stats = unified_fetch(
            output_dir=tmp_path, email="user@example.com", expansion_plan=plan
        )

        assert stats["total_fetched"] == 1
        assert (tmp_path / "europepmc" / "valid" / "PMC1.xml").is_file()

    @patch("text_fetch.fetch._fetch_from_expansion_plan")
    def test_requires_email(self, mock_fetch_plan: MagicMock, tmp_path: Path) -> None:
        """A plan's papers are all downloaded from NCBI, which needs an email."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=[],
        )

        with pytest.raises(ValueError, match="email"):
            unified_fetch(output_dir=tmp_path, expansion_plan=plan)

        mock_fetch_plan.assert_not_called()


class TestExpansionWithOtherSources:
    """Expansion applies to Europe PMC; the other sources are still fetched (#5)."""

    JATS = (
        "<pmc-articleset><article><front><article-meta>"
        '<article-id pub-id-type="doi">10.1/s1</article-id>'
        "<title-group><article-title>T</article-title></title-group>"
        "</article-meta></front></article></pmc-articleset>"
    )

    @patch("text_fetch.fetch._handle_europepmc_expansion")
    @patch("text_fetch.fetch._fetch_from_source")
    def test_every_source_is_fetched_in_order(
        self, mock_source: MagicMock, mock_expansion: MagicMock, tmp_path: Path
    ) -> None:
        """Each source runs in the order given, and the totals add up."""
        order: list[str] = []

        def fetch_source(**kwargs: Any) -> dict[str, Any]:
            order.append(kwargs["source"])
            return {"fetched": 2, "valid": 2, "incomplete": 0, "errors": 0}

        def expand(**kwargs: Any) -> dict[str, Any]:
            order.append("europepmc")
            return {
                "seeds_fetched": 1,
                "seeds_valid": 1,
                "expanded_fetched": 3,
                "expanded_valid": 2,
                "expanded_incomplete": 1,
                "expanded_errors": 1,
                "expansion_stats": {},
            }

        mock_source.side_effect = fetch_source
        mock_expansion.side_effect = expand
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["pmc", "europepmc", "biorxiv"]}
        )

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
        )

        assert order == ["pmc", "europepmc", "biorxiv"]
        assert mock_expansion.call_args.kwargs["output_dir"] == tmp_path / "europepmc"
        assert stats["total_fetched"] == 2 + 4 + 2
        assert stats["total_valid"] == 2 + 3 + 2
        assert stats["total_incomplete"] == 1
        assert stats["total_errors"] == 1
        assert stats["expansion"]["expanded_fetched"] == 3
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert set(manifest["per_source"]) == {"pmc", "europepmc", "biorxiv"}
        assert manifest["expansion"]["expand_references"] is True

    @patch("text_fetch.fetch._handle_europepmc_expansion")
    @patch("text_fetch.fetch._fetch_from_source")
    def test_expansion_failure_does_not_stop_other_sources(
        self, mock_source: MagicMock, mock_expansion: MagicMock, tmp_path: Path
    ) -> None:
        """A failed expansion is reported like any other failed source."""
        mock_source.return_value = {"fetched": 2, "valid": 2}
        mock_expansion.side_effect = RuntimeError("service down")
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["europepmc", "pmc"]}
        )

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_citations=True,
        )

        assert stats["per_source"]["europepmc"] == {"error": "service down"}
        assert stats["per_source"]["pmc"]["fetched"] == 2
        assert stats["total_errors"] == 1

    def test_expanded_papers_are_deduplicated_across_sources(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """A Europe PMC paper that PMC also saved is moved to _duplicates."""
        import re

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={
                "hitCount": 1,
                "resultList": {
                    "result": [
                        {"id": "S1", "source": "PMC", "pmcid": "PMC1", "doi": "10.1/s1"}
                    ]
                },
            },
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={"hitCount": 0, "referenceList": {"reference": []}},
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=self.JATS,
        )

        def fetch_pmc(**kwargs: Any) -> dict[str, Any]:
            saved = kwargs["output_dir"] / "valid" / "PMC1.xml"
            saved.parent.mkdir(parents=True)
            saved.write_text(self.JATS)
            return {"fetched": 1, "valid": 1, "incomplete": 0, "errors": 0}

        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["pmc", "europepmc"]}
        )
        with patch("text_fetch.fetch._fetch_from_source", side_effect=fetch_pmc):
            stats = unified_fetch(
                config=config,
                output_dir=tmp_path,
                email="user@example.com",
                expand_references=True,
            )

        assert stats["expansion"]["seeds_fetched"] == 1
        assert stats["duplicates_removed"] == 1
        assert (tmp_path / "pmc" / "valid" / "PMC1.xml").is_file()
        assert not (tmp_path / "europepmc" / "valid" / "PMC1.xml").exists()
        assert (tmp_path / "_duplicates" / "europepmc_valid_PMC1.xml").is_file()

    @pytest.mark.parametrize("failed_page", [1, 2])
    def test_failed_seed_search_fails_the_source(
        self, tmp_path: Path, requests_mock, failed_page: int
    ) -> None:
        """A search outage is a failed source, not an empty or partial seed list."""
        search = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        if failed_page == 1:
            requests_mock.get(search, status_code=500)
        else:
            requests_mock.get(
                f"{search}?cursorMark=*",
                json={
                    "hitCount": 2,
                    "nextCursorMark": "next",
                    "resultList": {
                        "result": [{"id": "1", "source": "MED", "pmcid": "PMC1"}]
                    },
                },
            )
            requests_mock.get(f"{search}?cursorMark=next", status_code=500)
        efetch = requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", text=""
        )
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["europepmc", "pmc"]}
        )

        with patch(
            "text_fetch.fetch._fetch_from_source", return_value={"fetched": 1}
        ) as mock_source:
            stats = unified_fetch(
                config=config,
                output_dir=tmp_path,
                email="user@example.com",
                expand_references=True,
            )

        error = stats["per_source"]["europepmc"]["error"]
        assert error.startswith("Europe PMC search failed")
        assert stats["total_errors"] == 1
        assert stats["expansion"] is None
        assert not efetch.called
        mock_source.assert_called_once()

    @patch("text_fetch.fetch._handle_europepmc_expansion")
    @patch("text_fetch.fetch._fetch_from_source")
    def test_workspace_holds_every_source(
        self, mock_source: MagicMock, mock_expansion: MagicMock, tmp_path: Path
    ) -> None:
        """In a workspace, both sources save to the workspace itself."""
        from text_fetch.workspace import Workspace

        mock_source.return_value = {"fetched": 2, "valid": 2}
        mock_expansion.return_value = {"seeds_fetched": 1, "seeds_valid": 1}
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["europepmc", "pmc"]}
        )

        stats = unified_fetch(
            config=config,
            workspace=ws,
            email="user@example.com",
            expand_references=True,
        )

        assert mock_expansion.call_args.kwargs["output_dir"] == ws.path
        assert mock_source.call_args.kwargs["output_dir"] == ws.path
        assert stats["total_fetched"] == 3
        assert set(stats["per_source"]) == {"europepmc", "pmc"}

    def test_expansion_requires_email(self, tmp_path: Path, requests_mock) -> None:
        """Without an email, expansion stops before any request is made."""
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(config=config, output_dir=tmp_path, expand_citations=True)

        assert "email" in stats["per_source"]["europepmc"]["error"]
        assert stats["total_errors"] == 1
        assert not requests_mock.request_history


class TestEuropepmcSourceDownloads:
    """The europepmc source downloads full text through NCBI (#17)."""

    def test_downloads_with_the_email(self, tmp_path: Path, requests_mock) -> None:
        """Both articles are downloaded, and NCBI receives the email and key."""
        hits = [
            {"id": "1", "source": "MED", "pmcid": "PMC1", "doi": "10.1/a"},
            {"id": "2", "source": "MED", "pmcid": "PMC2", "doi": "10.1/b"},
        ]
        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={"hitCount": 2, "resultList": {"result": hits}},
        )
        efetch = requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text=TestExpansionInvalidPmcid.JATS,
        )
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            api_key="test-key",
        )

        assert stats["total_fetched"] == 2
        assert efetch.call_count == 2
        assert efetch.last_request.qs["email"] == ["user@example.com"]
        assert efetch.last_request.qs["api_key"] == ["test-key"]
        valid = tmp_path / "europepmc" / "valid"
        assert sorted(p.name for p in valid.iterdir()) == ["PMC1.xml", "PMC2.xml"]


class TestResumeInSharedWorkspace:
    """Each source resumes from its own checkpoint in a workspace (#19)."""

    def test_pmc_resumes_after_europepmc_finished(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """PMC's unfinished paper is the only download when the run resumes."""
        from text_fetch.workspace import Workspace

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={
                "hitCount": 1,
                "resultList": {
                    "result": [
                        {"id": "9", "source": "MED", "pmcid": "PMC9", "doi": "10.1/e9"}
                    ]
                },
            },
        )
        unavailable = {"PMC2"}
        downloads: list[str] = []

        def fetch_pmc_xml(pmcid: str, **kwargs: Any) -> str | None:
            downloads.append(pmcid)
            return None if pmcid in unavailable else TestExpansionInvalidPmcid.JATS

        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["pmc", "europepmc"]}
        )
        with patch("text_fetch.ncbi.NCBIClient") as factory:
            # pmc uses the client as a context manager; europepmc doesn't
            client = factory.return_value
            client.__enter__.return_value = client
            client.search_pubmed.return_value = (["1", "2"], 2)
            client.get_pmcids.return_value = {"1": "PMC1", "2": "PMC2"}
            client.fetch_pmc_xml.side_effect = fetch_pmc_xml

            first = unified_fetch(config=config, workspace=ws, email="a@b.org")
            unavailable.clear()
            downloads.clear()
            second = unified_fetch(
                config=config, workspace=ws, email="a@b.org", resume=True
            )

        assert first["per_source"]["pmc"]["fetched"] == 1
        assert first["per_source"]["europepmc"]["fetched"] == 1
        assert downloads == ["PMC2"]
        assert second["per_source"]["pmc"]["resumed_from"] == 1


class TestDryRunScope:
    """A dry run never downloads anything (#9)."""

    @pytest.mark.parametrize(
        ("sources", "expand"),
        [
            (["pmc"], False),
            (["europepmc"], False),
            (["pmc"], True),
            (["europepmc", "pmc"], True),
        ],
        ids=["pmc", "europepmc", "pmc-expand", "mixed-expand"],
    )
    @patch("text_fetch.fetch._handle_europepmc_expansion")
    @patch("text_fetch.fetch._fetch_from_source")
    def test_dry_run_it_cannot_preview_is_refused(
        self,
        mock_source: MagicMock,
        mock_expansion: MagicMock,
        tmp_path: Path,
        sources: list[str],
        expand: bool,
    ) -> None:
        """Only a Europe PMC expansion can be previewed; anything else raises."""
        config = SearchConfig.from_dict({"author": "x", "sources": sources})

        with pytest.raises(ValueError, match="dry_run"):
            unified_fetch(
                config=config,
                output_dir=tmp_path / "out",
                email="user@example.com",
                expand_citations=expand,
                dry_run=True,
            )

        mock_source.assert_not_called()
        mock_expansion.assert_not_called()
        assert not (tmp_path / "out").exists()

    @patch("text_fetch.fetch._fetch_from_expansion_plan")
    def test_dry_run_with_plan_is_refused(
        self, mock_fetch_plan: MagicMock, tmp_path: Path
    ) -> None:
        """A plan is fetched as soon as it's given, so it can't be a dry run."""
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=[],
        )

        with pytest.raises(ValueError, match="dry_run"):
            unified_fetch(
                output_dir=tmp_path,
                email="user@example.com",
                expansion_plan=plan,
                dry_run=True,
            )

        mock_fetch_plan.assert_not_called()


class TestExpansionResolvesPmids:
    """Expanded papers are found by PMID, as the live API lists them (#6)."""

    def test_fetch_downloads_the_expanded_papers(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """References with a PMCID are downloaded; the others are counted."""
        apis = expansion_apis()
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
        )

        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        assert stats["expansion"]["expanded_fetched"] == 2
        assert stats["expansion"]["without_pmcid"] == 2
        valid = tmp_path / "europepmc" / "valid"
        assert sorted(p.name for p in valid.iterdir()) == [
            "PMC1.xml",
            "PMC11.xml",
            "PMC12.xml",
        ]
        # Both checkpoints are gone once every paper is done
        assert not list(tmp_path.rglob("checkpoint-*.json"))

    def test_dry_run_plan_lists_the_expanded_papers(
        self, tmp_path: Path, expansion_apis, capsys
    ) -> None:
        """The plan and the report show what will be downloaded and skipped."""
        from text_fetch.cli.fetch import _display_dry_run_report

        expansion_apis()
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            expand_references=True,
            dry_run=True,
        )
        _display_dry_run_report(stats, str(tmp_path), True, False)

        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.seed_pmcids == ["PMC1"]
        assert plan.expanded_pmcids == ["PMC11", "PMC12"]
        out = capsys.readouterr().out
        assert "With a PMCID (downloadable): 2" in out
        assert "Without a PMCID (skipped): 2" in out
        assert "Papers to download: 3" in out


class TestExpansionResume:
    """--resume picks up an interrupted expansion fetch where it stopped (#10)."""

    @pytest.fixture(autouse=True)
    def _save_every_paper(self, monkeypatch) -> None:
        """Save checkpoints after each paper, so an interruption keeps them."""
        from text_fetch.checkpoint import FetchCheckpoint

        monkeypatch.setattr(FetchCheckpoint, "should_save", lambda self: True)

    @staticmethod
    def _fetch(tmp_path: Path, resume: bool = False, **kwargs: Any) -> dict:
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})
        if "workspace" not in kwargs:
            kwargs["output_dir"] = tmp_path
        return unified_fetch(
            config=config,
            email="user@example.com",
            expand_references=True,
            resume=resume,
            **kwargs,
        )

    def test_resume_fetches_exactly_the_rest(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """The second run neither expands again nor repeats a download."""
        apis = expansion_apis(n_references=5)
        apis.fail_at = "PMC13"
        with pytest.raises(KeyboardInterrupt):
            self._fetch(tmp_path)

        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        checkpoints = tmp_path / "europepmc" / ".text-fetch"
        assert sorted(p.name for p in checkpoints.iterdir()) == [
            "checkpoint-europepmc-expanded.json",
            "checkpoint-europepmc-seeds.json",
        ]

        apis.fail_at = None
        apis.downloads.clear()
        before = len(apis.expansion_requests())
        stats = self._fetch(tmp_path, resume=True)

        assert apis.downloads == ["PMC13", "PMC14", "PMC15"]
        assert len(apis.expansion_requests()) == before
        assert stats["per_source"]["europepmc"]["resumed_from"] == 3
        assert stats["expansion"]["plan_reused"] == str(
            tmp_path / ".expansion_plan.json"
        )
        assert not checkpoints.exists() or not list(checkpoints.iterdir())

    def test_plan_for_other_settings_is_not_reused(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """A saved plan made with another depth is replaced, not fetched."""
        apis = expansion_apis()
        self._fetch(tmp_path, expansion_depth=2)
        apis.downloads.clear()
        before = len(apis.expansion_requests())

        self._fetch(tmp_path, resume=True)

        assert len(apis.expansion_requests()) > before
        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.expansion_config["depth"] == 1

    def test_without_resume_the_search_is_repeated(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """Only --resume reuses the saved plan."""
        apis = expansion_apis()
        self._fetch(tmp_path)
        before = len(apis.expansion_requests())

        self._fetch(tmp_path)

        assert len(apis.expansion_requests()) == 2 * before

    @pytest.mark.parametrize("fail_at", ["PMC1", "PMC12"], ids=["seeds", "expanded"])
    def test_interrupted_step_resumes_from_the_plan(
        self, tmp_path: Path, expansion_apis, fail_at: str
    ) -> None:
        """Interrupted in either step, the resumed run doesn't expand again."""
        apis = expansion_apis()
        apis.fail_at = fail_at
        with pytest.raises(KeyboardInterrupt):
            self._fetch(tmp_path)
        done = list(apis.downloads)
        apis.fail_at = None
        apis.downloads.clear()
        before = len(apis.expansion_requests())

        self._fetch(tmp_path, resume=True)

        assert len(apis.expansion_requests()) == before
        assert done + apis.downloads == ["PMC1", "PMC11", "PMC12"]

    def test_failed_lookup_keeps_both_checkpoints(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """A paper whose lookup failed is retried by the next --resume.

        Its failure leaves it out of the step's checkpoint, so the
        checkpoints must not be removed as if every paper were done.
        """
        apis = expansion_apis(n_references=4)
        apis.fail_at = "PMC13"
        with pytest.raises(KeyboardInterrupt):
            self._fetch(tmp_path)
        apis.fail_at = None
        apis.fail_lookup = {"PMC14"}
        apis.downloads.clear()

        second = self._fetch(tmp_path, resume=True)

        assert apis.downloads == ["PMC13"]
        assert second["total_errors"] == 1
        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.fetched_at is None

        apis.fail_lookup.clear()
        apis.downloads.clear()
        self._fetch(tmp_path, resume=True)

        assert apis.downloads == ["PMC14"]

    def test_fetched_plan_is_not_reused(self, tmp_path: Path, expansion_apis) -> None:
        """After a complete fetch, --resume searches and expands again."""
        apis = expansion_apis()
        self._fetch(tmp_path)
        plan = ExpansionPlan.from_json(tmp_path / ".expansion_plan.json")
        assert plan.fetched_at is not None
        apis.pmcids["13"] = "PMC13"
        apis.references.insert(0, {"id": "13", "source": "MED"})
        before = len(apis.expansion_requests())

        self._fetch(tmp_path, resume=True)

        assert len(apis.expansion_requests()) > before
        assert "PMC13" in apis.downloads

    def test_plan_from_an_older_version_is_not_reused(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """A plan without the seed limit can't be checked, so it's replaced."""
        apis = expansion_apis()
        apis.fail_at = "PMC11"
        with pytest.raises(KeyboardInterrupt):
            self._fetch(tmp_path)
        plan_path = tmp_path / ".expansion_plan.json"
        data = json.loads(plan_path.read_text())
        del data["expansion_config"]["max_results"]
        plan_path.write_text(json.dumps(data))
        apis.fail_at = None
        before = len(apis.expansion_requests())

        self._fetch(tmp_path, resume=True)

        assert len(apis.expansion_requests()) > before

    def test_update_does_not_restart_the_seeds(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """--update with --resume skips the seeds saved before the interruption.

        Finishing the seed step moves the workspace's update date; the
        resumed seed step must not treat that as a changed search.
        """
        from text_fetch.workspace import Workspace

        apis = expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        apis.fail_at = "PMC12"
        with pytest.raises(KeyboardInterrupt):
            self._fetch(tmp_path, workspace=ws, update=True)
        apis.fail_at = None
        apis.downloads.clear()

        stats = self._fetch(tmp_path, resume=True, workspace=ws, update=True)

        assert apis.downloads == ["PMC12"]
        europepmc = stats["per_source"]["europepmc"]
        assert europepmc["resumed_from"] == 2
        assert europepmc["duplicates_skipped"] == 0

    @pytest.mark.parametrize("same_plan", [True, False], ids=["same", "replaced"])
    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_finished_plan_file_is_marked(
        self, mock_fetch: MagicMock, tmp_path: Path, same_plan: bool
    ) -> None:
        """--from-plan marks its file fetched, unless it now holds another plan."""
        mock_fetch.return_value = {"fetched": 1, "valid": 1}
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=[],
        )
        plan_path = plan.save(tmp_path)
        loaded = ExpansionPlan.from_json(plan_path)
        if not same_plan:
            plan.created_at = "2026-01-01T00:00:00Z"
            plan.save(tmp_path)

        unified_fetch(
            output_dir=tmp_path, email="user@example.com", expansion_plan=loaded
        )

        fetched_at = ExpansionPlan.from_json(plan_path).fetched_at
        assert (fetched_at is not None) is same_plan

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_each_step_has_its_own_checkpoint(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        """Both steps get resume and their own checkpoint name."""
        mock_fetch.return_value = {"fetched": 0, "valid": 0}
        plan = ExpansionPlan(
            created_at="2025-01-25T12:00:00Z",
            text_fetch_version="0.3.2",
            config_file="test.json",
            query="test",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=["PMC2"],
        )
        config = SearchConfig.from_dict({"author": "x", "sources": ["europepmc"]})

        unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="user@example.com",
            resume=True,
            expansion_plan=plan,
        )

        calls = [c.kwargs for c in mock_fetch.call_args_list]
        assert [c["pmcids"] for c in calls] == [["PMC1"], ["PMC2"]]
        assert [c["checkpoint_name"] for c in calls] == [
            "europepmc-seeds",
            "europepmc-expanded",
        ]
        assert all(c["resume"] and c["keep_checkpoint"] for c in calls)


class TestExpansionFromConfig:
    """The config's expansion settings are used unless overridden (#25)."""

    def test_config_turns_expansion_on(self, tmp_path: Path, expansion_apis) -> None:
        """expand_references in the config expands without an argument."""
        apis = expansion_apis()
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["europepmc"], "expand_references": True}
        )

        stats = unified_fetch(config=config, output_dir=tmp_path, email="a@b.org")

        assert stats["expansion"]["expand_references"] is True
        assert "PMC11" in apis.downloads

    def test_argument_overrides_the_config(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """An explicit False turns the config's expansion off."""
        apis = expansion_apis()
        config = SearchConfig.from_dict(
            {"author": "x", "sources": ["europepmc"], "expand_references": True}
        )

        stats = unified_fetch(
            config=config,
            output_dir=tmp_path,
            email="a@b.org",
            expand_references=False,
        )

        assert stats["expansion"] is None
        assert apis.downloads == ["PMC1"]

    @patch("text_fetch.fetch._handle_europepmc_expansion")
    def test_depth_and_cap_come_from_the_config(
        self, mock_expansion: MagicMock, tmp_path: Path, requests_mock
    ) -> None:
        """expansion_depth and max_expansion are used; 0 overrides the cap."""
        mock_expansion.return_value = {}
        config = SearchConfig.from_dict(
            {
                "author": "x",
                "sources": ["europepmc"],
                "expand_citations": True,
                "expansion_depth": 2,
                "max_expansion": 50,
            }
        )

        unified_fetch(config=config, output_dir=tmp_path, email="a@b.org")
        unified_fetch(
            config=config, output_dir=tmp_path, email="a@b.org", max_expansion=0
        )

        first, second = (c.kwargs for c in mock_expansion.call_args_list)
        assert (first["expansion_depth"], first["max_expansion"]) == (2, 50)
        assert second["max_expansion"] is None
        assert first["expand_citations"] is True
        assert first["expand_references"] is False


class TestUnifiedUpdate:
    """--update in a unified fetch (#21, #22)."""

    CONFIG = {"author": "smith j", "sources": ["europepmc"]}

    @staticmethod
    def _queries(apis) -> list[str]:
        from urllib.parse import parse_qs, urlsplit

        return [
            parse_qs(urlsplit(url).query)["query"][0]
            for url in apis.expansion_requests()
            if "/search" in url
        ]

    def test_europepmc_source_filters_on_full_text_date(
        self, tmp_path: Path, expansion_apis, set_update_date
    ) -> None:
        """The config's query gets the update date; it used to be dropped."""
        from text_fetch.workspace import Workspace

        apis = expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(self.CONFIG)
        set_update_date(
            ws, "europepmc", "2025-06-01", {"query": config.to_europepmc_query()}
        )

        unified_fetch(config=config, workspace=ws, email="a@b.org", update=True)

        query = config.to_europepmc_query()
        assert self._queries(apis) == [f"({query}) AND FT_CDATE:[2025-05-25 TO *]"]

    def test_expansion_seed_search_filters_on_full_text_date(
        self, tmp_path: Path, expansion_apis, set_update_date
    ) -> None:
        """An update expands only from the seeds new since the last fetch."""
        from text_fetch.workspace import Workspace

        apis = expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(self.CONFIG)
        set_update_date(
            ws,
            "europepmc",
            "2025-06-01",
            {
                "query": config.to_europepmc_query(),
                "expand_references": True,
                "expand_citations": False,
                "depth": 1,
                "max_expansion": None,
                "max_results": 0,
            },
        )

        unified_fetch(
            config=config,
            workspace=ws,
            email="a@b.org",
            expand_references=True,
            update=True,
        )

        query = config.to_europepmc_query()
        assert self._queries(apis) == [f"({query}) AND FT_CDATE:[2025-05-25 TO *]"]
        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]

    def test_expansion_sets_the_update_date_once_every_paper_is_done(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        """A failed expanded paper keeps the old date, so an update finds it.

        Once the plan is fetched in full, the date is when its search ran.
        """
        from text_fetch.workspace import Workspace

        apis = expansion_apis()
        apis.fail_lookup = {"PMC12"}
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(self.CONFIG)
        options: dict[str, Any] = {"email": "a@b.org", "expand_references": True}

        first = unified_fetch(config=config, workspace=ws, **options)

        assert first["total_errors"] == 1
        assert Workspace.load(ws.path).get_source_record("europepmc") is None

        apis.fail_lookup.clear()
        second = unified_fetch(config=config, workspace=ws, resume=True, **options)

        assert second["total_errors"] == 0
        plan = ExpansionPlan.from_json(ws.path / ".expansion_plan.json")
        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record is not None and record.last_fetch == plan.created_at

    def test_failed_citation_list_retains_just_its_seed(
        self, tmp_path: Path, expansion_apis, requests_mock
    ) -> None:
        """Retry the affected seed even after its paper falls outside the date window."""
        import re

        from text_fetch.workspace import Workspace

        apis = expansion_apis()
        requests_mock.get(re.compile(r".*/references.*"), status_code=404)
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(self.CONFIG)

        stats = unified_fetch(
            config=config, workspace=ws, email="a@b.org", expand_references=True
        )

        assert stats["expansion"]["lookup_failed"] == 1
        assert stats["total_errors"] == 0
        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record is not None
        assert list(record.expansion_retries.values()) == [["PMC1"]]
        assert record.last_fetch
        # The old seed no longer appears in the date-limited search.
        requests_mock.get(
            re.compile(r"/search.*FT_CDATE", re.I),
            json={"hitCount": 0, "resultList": {"result": []}},
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={
                "hitCount": 1,
                "referenceList": {"reference": [{"source": "PMC", "id": "PMC20"}]},
            },
        )
        second = unified_fetch(
            config=config,
            workspace=ws,
            email="a@b.org",
            expand_references=True,
            update=True,
        )
        assert second["total_errors"] == 0
        assert "PMC20" in apis.downloads
        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record is not None and record.expansion_retries == {}

    def test_confirmed_preview_sets_date_only_in_its_source_workspace(
        self, tmp_path, expansion_apis
    ):
        from text_fetch.workspace import Workspace

        expansion_apis()
        ws = Workspace.init(tmp_path / "original")
        another = Workspace.init(tmp_path / "another")
        config = SearchConfig.from_dict({**self.CONFIG, "expand_references": True})
        preview = unified_fetch(config, workspace=ws, dry_run=True)
        plan = preview["expansion_result"]["expansion_plan"]

        unified_fetch(config, workspace=another, email="a@b.org", expansion_plan=plan)
        assert another.get_last_fetch_date("europepmc") is None
        unified_fetch(config, workspace=ws, email="a@b.org", expansion_plan=plan)
        assert ws.get_source_record("europepmc").last_fetch == plan.created_at

    def test_resume_capped_plan_fetches_only_the_unselected_tail(
        self, tmp_path, expansion_apis
    ):
        apis = expansion_apis()
        config = SearchConfig.from_dict({**self.CONFIG, "expand_references": True})
        options = dict(config=config, output_dir=tmp_path, email="a@b.org")
        preview = unified_fetch(**options, dry_run=True)
        plan = preview["expansion_result"]["expansion_plan"]
        unified_fetch(**options, expansion_plan=plan, max_expansion=1)
        assert apis.downloads == ["PMC1", "PMC11"]
        assert ExpansionPlan.from_json(plan.path).fetched_at is None
        requests = apis.expansion_requests()

        resumed = unified_fetch(**options, resume=True)
        assert resumed["total_fetched"] == 1
        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        assert apis.expansion_requests() == requests
        assert ExpansionPlan.from_json(plan.path).fetched_at is not None

    def test_explicit_plan_does_not_advance_search(
        self, tmp_path, expansion_apis, set_update_date
    ):
        from text_fetch.workspace import Workspace

        expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", {"query": "original"})
        plan = ExpansionPlan(
            created_at="2026-01-02T00:00:00+00:00",
            text_fetch_version="0.3.4",
            config_file="",
            query="different",
            sources=["europepmc"],
            seed_pmcids=["PMC1"],
            expanded_pmcids=[],
        )
        stats = unified_fetch(expansion_plan=plan, workspace=ws, email="a@b.org")
        assert stats["total_fetched"] == 1
        assert ws.get_last_fetch_date("europepmc") == "2025-06-01"

    def test_expansion_budget_cannot_clear_an_unvisited_retry(
        self, tmp_path, requests_mock, expansion_apis
    ):
        from text_fetch.checkpoint import compute_config_hash
        from text_fetch.workspace import Workspace

        expansion_apis()
        config = SearchConfig.from_dict(self.CONFIG)
        key = compute_config_hash(
            dict(
                query=config.to_europepmc_query(),
                max_results=0,
                expand_references=True,
                expand_citations=False,
                depth=1,
                max_expansion=1,
            )
        )
        ws = Workspace.init(tmp_path / "ws")
        ws.update_source_record(
            "europepmc",
            0,
            key,
            "2025-06-01T00:00:00+00:00",
            retry_pmcids=([], ["PMC9"]),
        )
        result = unified_fetch(
            config=config,
            workspace=ws,
            email="a@b.org",
            update=True,
            expand_references=True,
            max_expansion=1,
        )
        assert result["total_errors"] == 0
        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record.expansion_retries[key] == ["PMC9"]
        assert record.search_dates[key].startswith("2025-06-01")

    def test_interrupted_update_resumes_the_saved_plan(
        self, tmp_path: Path, expansion_apis, set_update_date, monkeypatch
    ) -> None:
        """The update date doesn't move until the plan is done, so --update
        --resume searches with the same date and reuses the plan."""
        from text_fetch.checkpoint import FetchCheckpoint
        from text_fetch.workspace import Workspace

        monkeypatch.setattr(FetchCheckpoint, "should_save", lambda self: True)
        apis = expansion_apis()
        apis.fail_at = "PMC12"
        ws = Workspace.init(tmp_path / "ws")
        config = SearchConfig.from_dict(self.CONFIG)
        set_update_date(
            ws,
            "europepmc",
            "2025-06-01",
            {
                "query": config.to_europepmc_query(),
                "expand_references": True,
                "expand_citations": False,
                "depth": 1,
                "max_expansion": None,
                "max_results": 0,
            },
        )
        options: dict[str, Any] = {
            "email": "a@b.org",
            "expand_references": True,
            "update": True,
        }
        with pytest.raises(KeyboardInterrupt):
            unified_fetch(config=config, workspace=ws, **options)
        assert Workspace.load(ws.path).get_last_fetch_date("europepmc") == (
            "2025-06-01"
        )
        apis.fail_at = None
        apis.downloads.clear()
        before = len(apis.expansion_requests())

        stats = unified_fetch(config=config, workspace=ws, resume=True, **options)

        assert len(apis.expansion_requests()) == before
        assert apis.downloads == ["PMC12"]
        assert stats["expansion"]["plan_reused"]
        plan = ExpansionPlan.from_json(ws.path / ".expansion_plan.json")
        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record is not None and record.last_fetch == plan.created_at
