"""CLI integration tests using Click's CliRunner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from text_fetch.cli import cli

if TYPE_CHECKING:
    pass


@pytest.fixture
def runner() -> CliRunner:
    """Create a CliRunner instance."""
    return CliRunner()


@pytest.fixture
def mock_config_file(tmp_path: Path) -> Path:
    """Create a test JSON search config file."""
    config = {
        "name": "test_corpus",
        "author": "hlavacek ws",
        "keywords": ["systems biology"],
        "sources": ["pmc"],
        "max_results_per_source": 10,
    }
    config_path = tmp_path / "search.json"
    config_path.write_text(json.dumps(config))
    return config_path


@pytest.fixture
def mock_toml_config(tmp_path: Path) -> Path:
    """Create a test TOML config file."""
    config_content = """
[ncbi]
email = "test@example.com"
api_key = "test-api-key"

[grobid]
url = "http://localhost:8070"
"""
    config_path = tmp_path / "text-fetch.toml"
    config_path.write_text(config_content)
    return config_path


class TestConfigCommand:
    """Tests for the config command."""

    def test_config_show(self, runner: CliRunner, tmp_path: Path) -> None:
        """--show displays current configuration."""
        # Create temp config
        config_file = tmp_path / "text-fetch.toml"
        config_file.write_text('[ncbi]\nemail = "test@example.com"\n')

        with runner.isolated_filesystem(temp_dir=tmp_path):
            # Copy config to current dir
            (Path.cwd() / "text-fetch.toml").write_text(
                '[ncbi]\nemail = "test@example.com"\n'
            )
            result = runner.invoke(cli, ["config", "--show"])

        assert result.exit_code == 0
        assert "test@example.com" in result.output

    def test_config_no_file(self, runner: CliRunner, tmp_path: Path) -> None:
        """Handles missing config file gracefully."""
        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(cli, ["config", "--show"])

        assert result.exit_code == 0
        assert "(not set)" in result.output or "Not found" in result.output

    def test_config_shows_grobid_url(self, runner: CliRunner, tmp_path: Path) -> None:
        """Shows GROBID URL configuration."""
        with runner.isolated_filesystem(temp_dir=tmp_path):
            # Create config with grobid
            (Path.cwd() / "text-fetch.toml").write_text(
                '[grobid]\nurl = "http://localhost:8070"\n'
            )
            result = runner.invoke(cli, ["config", "--show"])

        assert result.exit_code == 0
        assert "http://localhost:8070" in result.output


class TestPmcFetchCommand:
    """Tests for the pmc fetch command."""

    def test_pmc_fetch_requires_query_or_config(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """Fails without --config-file or --query."""
        result = runner.invoke(cli, ["pmc", "fetch", "--out", str(tmp_path / "output")])

        assert result.exit_code != 0
        assert "Either --config-file or --query is required" in result.output

    def test_pmc_fetch_requires_email(
        self, runner: CliRunner, tmp_path: Path, mock_config_file: Path
    ) -> None:
        """Fails without email when no config provides it."""
        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "pmc",
                    "fetch",
                    "--config-file",
                    str(mock_config_file),
                    "--out",
                    str(tmp_path / "output"),
                ],
            )

        assert result.exit_code != 0
        assert "email" in result.output.lower()

    @patch("text_fetch.pmc.fetch_pmc")
    def test_pmc_fetch_with_query_and_email(
        self,
        mock_fetch_pmc: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Succeeds with query and email."""
        mock_fetch_pmc.return_value = {
            "pmids_matched": 10,
            "pmids_found": 10,
            "pmcids_available": 5,
            "fetched": 5,
            "valid": 4,
            "incomplete": 1,
            "skipped": 0,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "pmc",
                    "fetch",
                    "--query",
                    "hlavacek ws[au]",
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        assert "Fetch complete" in result.output
        mock_fetch_pmc.assert_called_once()

    @patch("text_fetch.pmc.fetch_pmc")
    def test_pmc_fetch_with_config_file(
        self,
        mock_fetch_pmc: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
        mock_config_file: Path,
    ) -> None:
        """Succeeds with config file and email."""
        mock_fetch_pmc.return_value = {
            "pmids_matched": 10,
            "pmids_found": 10,
            "pmcids_available": 5,
            "fetched": 5,
            "valid": 4,
            "incomplete": 1,
            "skipped": 0,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "pmc",
                    "fetch",
                    "--config-file",
                    str(mock_config_file),
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        assert "Fetch complete" in result.output

    @patch("text_fetch.pmc.fetch_pmc")
    def test_pmc_fetch_verbose_mode(
        self,
        mock_fetch_pmc: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Verbose mode shows additional info."""
        mock_fetch_pmc.return_value = {
            "pmids_matched": 0,
            "pmids_found": 0,
            "pmcids_available": 0,
            "fetched": 0,
            "valid": 0,
            "incomplete": 0,
            "skipped": 0,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "pmc",
                    "fetch",
                    "--query",
                    "test",
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                    "-v",
                ],
            )

        assert result.exit_code == 0
        assert "Using NCBI email" in result.output


class TestUnifiedFetchCommand:
    """Tests for the unified fetch command."""

    @pytest.mark.parametrize("source", ["biorxiv", "medrxiv", "chemrxiv", "europepmc"])
    @pytest.mark.parametrize("unified", [True, False], ids=["unified", "standalone"])
    def test_failed_second_page_exits_without_advancing_workspace(
        self, runner, tmp_path, requests_mock, monkeypatch, source, unified
    ):
        from text_fetch.biorxiv import BiorxivClient
        from text_fetch.checkpoint import FetchCheckpoint, get_checkpoint_path
        from text_fetch.chemrxiv import ChemrxivClient
        from text_fetch.common import RateLimiter
        from text_fetch.europepmc import EuropePMCClient
        from text_fetch.workspace import Workspace

        monkeypatch.setattr(RateLimiter, "wait", lambda self: None)
        monkeypatch.setattr("time.sleep", lambda _: None)
        if source == "chemrxiv":
            url = f"{ChemrxivClient.BASE_URL}{ChemrxivClient.WORKS}?cursor="
            first_url, next_url = url + "*", url + "next"
            first = {
                "message": {
                    "total-results": 2,
                    "next-cursor": "next",
                    "items": [
                        {
                            "DOI": "10.26434/chemrxiv-2024-one",
                            "posted": {"date-parts": [[2024, 1, 1]]},
                        }
                    ],
                }
            }
            options = ["--term", "optics"]
        elif source == "europepmc":
            url = f"{EuropePMCClient.BASE_URL}/search?cursorMark="
            first_url, next_url = url + "*", url + "next"
            first = {
                "hitCount": 2,
                "nextCursorMark": "next",
                "resultList": {"result": [{"id": "1"}]},
            }
            options = ["--query", "optics"]
        else:
            url = f"{BiorxivClient.BASE_URL}/details/{source}/2024-01-01/2024-01-31/"
            first_url, next_url = url + "0", url + "1"
            first = {
                "messages": [{"status": "ok", "cursor": 0, "count": 1, "total": 2}],
                "collection": [{"doi": "10.1101/match"}],
            }
            options = ["--start-date", "2024-01-01", "--end-date", "2024-01-31"]

        requests_mock.get(first_url, json=first)
        failed = requests_mock.get(next_url, status_code=503)
        ws = Workspace.init(tmp_path / "ws")
        checkpoint = get_checkpoint_path(ws.path, source)
        FetchCheckpoint.create({"query": "optics"}, source, 2, ws.path).save(checkpoint)
        original = checkpoint.read_bytes()
        command = [source, "fetch", *options]
        if unified:
            config = {
                "sources": [source],
                "date_range": {"start": "2024/01/01", "end": "2024/01/31"},
            }
            config_path = tmp_path / "config.json"
            config_path.write_text(json.dumps(config))
            command = ["fetch", "--config-file", str(config_path)]
        if source == "europepmc":
            command += ["--email", "test@example.com"]
        result = runner.invoke(
            cli,
            [
                *command,
                "--out",
                str(tmp_path / "out"),
                "--workspace",
                str(ws.path),
                "--update",
                "--resume",
            ],
        )
        assert failed.called, result.output
        assert result.exit_code == 1, result.output
        assert "search failed" in result.output.lower()
        assert Workspace.load(ws.path).get_last_fetch_date(source) is None
        assert checkpoint.read_bytes() == original

    @pytest.mark.parametrize("command", [["fetch"], ["pmc", "fetch"]])
    @pytest.mark.parametrize(
        "payload",
        [
            {"esearchresult": ["malformed response"]},
            {
                "esearchresult": {
                    "ERROR": "Search backend unavailable",
                    "count": "0",
                    "idlist": [],
                }
            },
        ],
    )
    def test_pmc_search_error_exits_nonzero(
        self, runner, tmp_path, mock_config_file, requests_mock, command, payload
    ):
        from text_fetch.ncbi import NCBIClient

        requests_mock.get(f"{NCBIClient.BASE_URL}/esearch.fcgi", json=payload)
        result = runner.invoke(
            cli,
            [
                *command,
                "--config-file",
                str(mock_config_file),
                "--out",
                str(tmp_path / "out"),
                "--email",
                "test@example.com",
            ],
        )
        assert result.exit_code == 1
        assert "PubMed search failed" in result.output
        assert requests_mock.call_count == 1

    @pytest.mark.parametrize(
        ("config_limits", "args", "selected"),
        [
            ({}, [], 4),
            ({"max_results_per_source": 2}, [], 2),
            (
                {
                    "max_results_per_source": 2,
                    "source_options": {"pmc": {"max_results": 0}},
                },
                [],
                4,
            ),
            ({"source_options": {"pmc": {"max_results": 1}}}, [], 1),
            (
                {"source_options": {"pmc": {"max_results": 1}}},
                ["--max-results", "3"],
                3,
            ),
            ({"max_results_per_source": 1}, ["--max-results", "0"], 4),
            (
                {"source_options": {"pmc": {"max_results": 1}}},
                ["--max-results", "all"],
                4,
            ),
        ],
    )
    def test_result_limits_reach_pmc_full_text_lookup(
        self,
        tmp_path,
        runner,
        requests_mock,
        monkeypatch,
        config_limits,
        args,
        selected,
    ):
        from text_fetch.common import RateLimiter
        from text_fetch.ncbi import NCBIClient
        from text_fetch.query import SearchConfig

        monkeypatch.setattr(RateLimiter, "wait", lambda self: None)
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"keywords": ["optics"], **config_limits}))
        output = tmp_path / "output"
        pmids = ["1", "2", "3", "4"]
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esearch.fcgi",
            json=lambda r, _: {
                "esearchresult": {
                    "count": "4",
                    "idlist": pmids[: int(r.qs["retmax"][0])],
                }
            },
        )
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esummary.fcgi",
            json={"result": {"1": {"pubtype": ["Journal Article"]}}},
        )
        lookup = requests_mock.get(
            NCBIClient.ID_CONVERTER_URL,
            json={"records": [{"requested-id": "1", "pmid": 1, "pmcid": "PMC101"}]},
        )
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/efetch.fcgi",
            text="<article><front><article-meta><title-group><article-title>Optics</article-title>"
            "</title-group></article-meta></front><body><p>Light.</p></body></article>",
        )
        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                str(config_path),
                "--out",
                str(output),
                "--email",
                "test@example.com",
                *args,
            ],
        )
        assert result.exit_code == 0, result.output
        assert lookup.last_request.qs["ids"] == [",".join(pmids[:selected])]
        assert f"{selected} of 4 matching PMIDs selected" in result.output
        manifest = json.loads((output / "manifest.json").read_text())
        stats = manifest["per_source"]["pmc"]
        assert (stats["pmids_found"], stats["pmids_matched"], stats["fetched"]) == (
            selected,
            4,
            1,
        )
        assert len(list((output / "pmc").rglob("PMC101.xml"))) == 1
        restored = SearchConfig.from_dict(manifest["config"])
        assert restored.result_limit("pmc") == (0 if selected == 4 else selected)

    @pytest.mark.parametrize("value", ["-1", "many"])
    def test_invalid_result_limit_is_a_usage_error(
        self, runner, mock_config_file, tmp_path, value
    ):
        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                str(mock_config_file),
                "--out",
                str(tmp_path),
                "--max-results",
                value,
            ],
        )
        assert result.exit_code == 2
        assert "--max-results" in result.output

    def test_fetch_requires_config_file(self, runner: CliRunner) -> None:
        """Fails without --config-file."""
        result = runner.invoke(cli, ["fetch", "--out", "./output"])

        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    @patch("text_fetch.fetch.unified_fetch")
    def test_fetch_with_pmc_source(
        self,
        mock_unified_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches from PMC source."""
        mock_unified_fetch.return_value = {
            "sources": ["pmc"],
            "per_source": {
                "pmc": {"fetched": 5, "valid": 4, "incomplete": 1, "errors": 0}
            },
            "total_fetched": 5,
            "total_valid": 4,
            "total_incomplete": 1,
            "total_errors": 0,
            "duplicates_removed": 0,
            "unique_dois": [],
        }

        config = {"author": "test", "sources": ["pmc"]}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(config_path),
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        assert "Unified fetch complete" in result.output
        mock_unified_fetch.assert_called_once()

    @patch("text_fetch.fetch.unified_fetch")
    def test_fetch_with_multiple_sources(
        self,
        mock_unified_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches from multiple sources."""
        mock_unified_fetch.return_value = {
            "sources": ["pmc", "europepmc"],
            "per_source": {
                "pmc": {"fetched": 5, "valid": 4, "incomplete": 1, "errors": 0},
                "europepmc": {"fetched": 10, "valid": 8, "incomplete": 2, "errors": 0},
            },
            "total_fetched": 15,
            "total_valid": 12,
            "total_incomplete": 3,
            "total_errors": 0,
            "duplicates_removed": 2,
            "unique_dois": [],
        }

        config = {"author": "test", "sources": ["pmc", "europepmc"]}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(config_path),
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        assert "pmc" in result.output
        assert "europepmc" in result.output

    @patch("text_fetch.fetch.unified_fetch")
    def test_fetch_override_sources(
        self,
        mock_unified_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """--sources overrides config sources."""
        mock_unified_fetch.return_value = {
            "sources": ["europepmc"],
            "per_source": {
                "europepmc": {"fetched": 5, "valid": 5, "incomplete": 0, "errors": 0}
            },
            "total_fetched": 5,
            "total_valid": 5,
            "total_incomplete": 0,
            "total_errors": 0,
            "duplicates_removed": 0,
            "unique_dois": [],
        }

        # Config has pmc, but we override to europepmc
        config = {"author": "test", "sources": ["pmc"]}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(config_path),
                    "--sources",
                    "europepmc",
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        # Verify SearchConfig was modified (check call args)
        call_kwargs = mock_unified_fetch.call_args.kwargs
        assert call_kwargs["config"].sources == ["europepmc"]

    @patch("text_fetch.fetch.unified_fetch")
    def test_fetch_no_dedupe_flag(
        self,
        mock_unified_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """--no-dedupe disables deduplication."""
        mock_unified_fetch.return_value = {
            "sources": ["pmc"],
            "per_source": {"pmc": {"fetched": 5, "valid": 5}},
            "total_fetched": 5,
            "total_valid": 5,
            "total_incomplete": 0,
            "total_errors": 0,
            "duplicates_removed": 0,
            "unique_dois": [],
        }

        config = {"author": "test", "sources": ["pmc"], "deduplicate_by_doi": True}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(config_path),
                    "--email",
                    "test@example.com",
                    "--no-dedupe",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        call_kwargs = mock_unified_fetch.call_args.kwargs
        assert call_kwargs["config"].deduplicate_by_doi is False

    @patch("text_fetch.fetch.unified_fetch")
    def test_fetch_handles_source_error(
        self,
        mock_unified_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Displays source errors properly."""
        mock_unified_fetch.return_value = {
            "sources": ["pmc", "europepmc"],
            "per_source": {
                "pmc": {"error": "API error"},
                "europepmc": {"fetched": 10, "valid": 8},
            },
            "total_fetched": 10,
            "total_valid": 8,
            "total_incomplete": 0,
            "total_errors": 1,
            "duplicates_removed": 0,
            "unique_dois": [],
        }

        config = {"author": "test", "sources": ["pmc", "europepmc"]}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(config_path),
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 1
        assert "A source failed." in result.output
        assert "pmc: ERROR - API error" in result.output
        assert "Total errors: 1" in result.output

    @pytest.mark.parametrize("key", ["search_error", "error"])
    def test_partial_archive_after_search_failure(
        self, runner, tmp_path, mock_config_file, key
    ):
        import tarfile

        output = tmp_path / "out"
        article = output / "pmc" / "valid" / "PMC1.xml"
        article.parent.mkdir(parents=True)
        article.write_text("<article/>")
        stats = {
            "per_source": {
                "arxiv": {key: "arXiv search failed", "errors": 1},
                "pmc": {"fetched": 1, "valid": 1},
            },
            "total_fetched": 1,
            "total_valid": 1,
            "total_incomplete": 0,
            "total_errors": 1,
            "duplicates_removed": 0,
        }
        with patch("text_fetch.fetch.unified_fetch", return_value=stats):
            result = runner.invoke(
                cli,
                [
                    "fetch",
                    "--config-file",
                    str(mock_config_file),
                    "--sources",
                    "arxiv,pmc",
                    "--email",
                    "test@example.com",
                    "--out",
                    str(output),
                    "--tarball-only",
                ],
            )
        assert result.exit_code == 1, result.output
        assert "arXiv search failed" in result.output
        with tarfile.open(output / "unified_corpus.tar.gz") as archive:
            assert "pmc/valid/PMC1.xml" in archive.getnames()
        assert article.is_file()

    @pytest.mark.parametrize("flag", ["--tarball", "--tarball-only"])
    def test_archive_write_failure_fails_fetch_and_keeps_xml(
        self, runner, tmp_path, expansion_apis, flag
    ):
        expansion_apis(0)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "x", "sources": ["europepmc"]}))
        output = tmp_path / "out"
        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                str(config),
                "--expand-references",
                "--out",
                str(output),
                "--email",
                "a@b.org",
                flag,
                "--tarball-name",
                "missing/corpus.tar.gz",
            ],
        )
        assert result.exit_code == 1, result.output
        assert "Failed to create tarball" in result.output
        assert (output / "europepmc/valid/PMC1.xml").is_file()
        assert not (output / "missing/corpus.tar.gz").exists()

    def test_failed_search_preserves_previous_archive(
        self, runner, tmp_path, mock_config_file, requests_mock
    ):
        from text_fetch.arxiv import ArxivClient

        archive = tmp_path / "unified_corpus.tar.gz"
        archive.write_bytes(b"previous archive")
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        requests_mock.get(ArxivClient.BASE_URL, status_code=400)
        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                str(mock_config_file),
                "--sources",
                "arxiv",
                "--out",
                str(tmp_path),
                "--grobid-url",
                "http://grobid.test",
                "--tarball-only",
            ],
        )
        assert result.exit_code == 1, result.output
        assert "arXiv search failed" in result.output
        assert archive.read_bytes() == b"previous archive"


class TestBiorxivFetchCommand:
    """Tests for biorxiv fetch command."""

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_biorxiv_fetch_by_days(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches by recent days."""
        mock_fetch.return_value = {
            "articles_found": 10,
            "jats_direct": 8,
            "pdf_converted": 2,
            "valid": 9,
            "incomplete": 1,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "biorxiv",
                    "fetch",
                    "--days",
                    "7",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        assert "Fetch complete" in result.output
        mock_fetch.assert_called_once()

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_biorxiv_fetch_by_date_range(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches by date range."""
        mock_fetch.return_value = {
            "articles_found": 5,
            "jats_direct": 5,
            "pdf_converted": 0,
            "valid": 5,
            "incomplete": 0,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "biorxiv",
                    "fetch",
                    "--start-date",
                    "2024-01-01",
                    "--end-date",
                    "2024-01-31",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        mock_fetch.assert_called_once()


class TestEuropepmcFetchCommand:
    """Tests for europepmc fetch command."""

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_europepmc_fetch_by_author(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches by author."""
        mock_fetch.return_value = {
            "articles_found": 20,
            "full_text_available": 15,
            "fetched": 15,
            "valid": 14,
            "incomplete": 1,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "europepmc",
                    "fetch",
                    "--author",
                    "hlavacek ws",
                    "--email",
                    "test@example.com",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        # The europepmc CLI now shows detailed output format
        assert "SEED PAPERS" in result.output or "Fetch complete" in result.output

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_europepmc_fetch_passes_pmcids_through(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Valid --pmcid values reach the fetcher unchanged.

        Unchanged, so that a checkpoint written by an earlier run of the same
        command still matches on --resume. Control: main also passed them on.
        """
        mock_fetch.return_value = {
            "articles_found": 2,
            "full_text_available": 2,
            "fetched": 2,
            "valid": 2,
            "incomplete": 0,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                ["europepmc", "fetch", "--pmcid", "pmc123", "--pmcid", "Pmc456"]
                + ["--email", "test@example.com", "--out", "./output"],
            )

        assert result.exit_code == 0, result.output
        assert mock_fetch.call_args.kwargs["pmcids"] == ["pmc123", "Pmc456"]

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_europepmc_fetch_rejects_bad_pmcid(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """A malformed --pmcid is a usage error, and nothing is fetched (#30)."""
        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                ["europepmc", "fetch", "--pmcid", "PMCPMC1", "--out", "./output"],
            )

        assert result.exit_code == 2
        assert "Invalid PMC ID" in result.output
        mock_fetch.assert_not_called()


class TestEuropepmcExpansionInvalidPmcid:
    """A malformed PMCID from a batch lookup skips one paper (#30)."""

    def test_bad_lookup_pmcid_does_not_abort(
        self, runner: CliRunner, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """Seeds and good expanded papers are saved; the bad one is skipped."""
        from urllib.parse import parse_qs, urlsplit

        from text_fetch.europepmc import ExpansionResult

        monkeypatch.setenv("HOME", str(tmp_path))
        records = {
            "PMC1": {"id": "PMC1", "source": "PMC", "pmcid": "PMC1"},
            "PMC10": {"id": "10", "source": "MED", "pmid": "10", "pmcid": "PMC10"},
            "PMC20": {"id": "PMC20", "source": "PMC", "pmcid": "PMC20"},
        }

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            if query.startswith("EXT_ID:"):
                hits = [
                    records["PMC10"],
                    {"id": "11", "source": "MED", "pmid": "11", "pmcid": "PMC11a"},
                ]
            elif query.startswith("PMCID:"):
                ids = query.removeprefix("PMCID:(").removesuffix(")").split(" OR ")
                hits = [records[i] for i in ids]
            else:
                hits = [records["PMC1"]]
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search", json=search
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text="<pmc-articleset><article><front><article-meta><title-group>"
            "<article-title>T</article-title></title-group></article-meta>"
            "</front></article></pmc-articleset>",
        )
        expansion = ExpansionResult(
            expanded_papers={
                1: [
                    {"id": "10", "source": "MED", "_expansion_type": "references"},
                    {"id": "11", "source": "MED", "_expansion_type": "references"},
                    # PMC-source record: its id is the PMCID
                    {"id": "PMC20", "source": "PMC", "_expansion_type": "references"},
                ]
            },
            expansion_stats={"references_found": 3, "total_unique": 3},
        )

        with (
            runner.isolated_filesystem(temp_dir=tmp_path),
            patch("text_fetch.europepmc.expand_papers", return_value=expansion),
        ):
            result = runner.invoke(
                cli,
                ["europepmc", "fetch", "--query", "x", "--expand-references"]
                + ["--email", "user@example.com", "--out", "o", "--yes"],
            )
            files = sorted(p.name for p in Path("o", "valid").iterdir())

        assert result.exit_code == 0, result.output
        assert files == ["PMC1.xml", "PMC10.xml", "PMC20.xml"]
        assert "2 downloadable, 1 without full-text" in result.output

    def test_malformed_cli_seed_not_expanded(
        self, runner: CliRunner, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """europepmc fetch drops a seed with a malformed PMCID before expanding."""
        from text_fetch.europepmc import ExpansionResult

        monkeypatch.setenv("HOME", str(tmp_path))
        hits = [
            {"id": "PMC1", "source": "PMC", "pmcid": "PMC1"},
            {"id": "2", "source": "MED", "pmid": "2", "pmcid": "PMC22a"},
        ]
        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={"hitCount": 2, "resultList": {"result": hits}},
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text="<pmc-articleset><article><front><article-meta><title-group>"
            "<article-title>T</article-title></title-group></article-meta>"
            "</front></article></pmc-articleset>",
        )

        with (
            runner.isolated_filesystem(temp_dir=tmp_path),
            patch(
                "text_fetch.europepmc.expand_papers",
                return_value=ExpansionResult(),
            ) as expand,
        ):
            result = runner.invoke(
                cli,
                ["europepmc", "fetch", "--query", "x", "--expand-references"]
                + ["--email", "user@example.com", "--out", "o", "--yes"],
            )

        assert result.exit_code == 0, result.output
        seeds = expand.call_args.kwargs["seeds"]
        assert [s.pmcid for s in seeds] == ["PMC1"]


class TestFetchFromPlanCommand:
    """Tests for fetch --from-plan input validation."""

    @patch("text_fetch.fetch.unified_fetch")
    def test_plan_without_valid_pmcids_is_refused(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """A plan with no valid PMC ID exits 1 and fetches nothing (#30).

        An empty ID list must never reach the fetcher as "search everything".
        """
        plan = tmp_path / "plan.json"
        plan.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.2",
                    "config_file": "test.json",
                    "query": "test",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["PMC1a"],
                    "expanded_pmcids": ["PMCPMC2"],
                }
            )
        )

        result = runner.invoke(
            cli,
            ["fetch", "--from-plan", str(plan), "--out", str(tmp_path / "o"), "-y"],
        )

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)  # a ClickException
        assert "lists no valid PMC IDs" in result.output
        assert "LOADING EXPANSION PLAN" not in result.output
        mock_fetch.assert_not_called()


def _write_plan(path: Path) -> Path:
    """Write a small valid expansion plan and return its path."""
    path.write_text(
        json.dumps(
            {
                "created_at": "2025-01-25T12:00:00Z",
                "text_fetch_version": "0.3.2",
                "config_file": "test.json",
                "query": "test",
                "sources": ["europepmc"],
                "seed_pmcids": ["PMC1"],
                "expanded_pmcids": [],
            }
        )
    )
    return path


def _plan_fetch_args(plan: Path, output: Path, *options: str) -> list[str]:
    return [
        "fetch",
        "--from-plan",
        str(plan),
        "--yes",
        "--email",
        "a@b.org",
        "--out",
        str(output),
        *options,
    ]


def _fake_preview(source: str, config: object, **kwargs: object) -> dict:
    """A preview_source result: 5 matches, 2 selected."""
    return {
        "source": source,
        "query": "q",
        "matched": 5,
        "matched_is_estimate": False,
        "max_results": 2,
        "selected": 2,
        "truncated": True,
        "samples": [
            {
                "id": "PMC1",
                "title": "A sample paper",
                "doi": "10.1/1",
                "pmcid": "PMC1",
                "pmid": None,
                "date": None,
            }
        ],
        "notes": [],
    }


class TestFetchDryRunScope:
    """fetch --dry-run previews every source before downloading (#9, #70)."""

    @pytest.mark.parametrize(
        ("sources", "flags"),
        [
            ("pmc", []),
            ("europepmc", []),
            ("pmc", ["--expand"]),
            ("biorxiv,arxiv,osti", []),
        ],
        ids=["pmc", "europepmc", "pmc-expand", "preprints"],
    )
    @patch("text_fetch.preview.preview_source", side_effect=_fake_preview)
    @patch("text_fetch.fetch.unified_fetch")
    def test_previews_and_fetches_nothing_when_declined(
        self,
        mock_fetch: MagicMock,
        mock_preview: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
        mock_config_file: Path,
        sources: str,
        flags: list[str],
    ) -> None:
        """Each source is searched for a count and samples; nothing is fetched."""
        result = runner.invoke(
            cli,
            ["fetch", "--config-file", str(mock_config_file), "--sources", sources]
            + [*flags, "--dry-run", "--email", "test@example.com"]
            + ["--out", str(tmp_path / "out")],
            input="n\n",
        )

        assert result.exit_code == 0, result.output
        assert "DRY-RUN PREVIEW (nothing downloaded)" in result.output
        assert "5 matched, 2 selected" in result.output
        assert "A sample paper (doi:10.1/1, PMC1)" in result.output
        assert "Fetch cancelled." in result.output
        assert [c.args[0] for c in mock_preview.call_args_list] == sources.split(",")
        mock_fetch.assert_not_called()
        assert not (tmp_path / "out").exists()

    @patch("text_fetch.preview.preview_source", side_effect=_fake_preview)
    @patch("text_fetch.fetch.unified_fetch")
    def test_yes_fetches_after_the_preview(
        self,
        mock_fetch: MagicMock,
        mock_preview: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
        mock_config_file: Path,
    ) -> None:
        """--dry-run --yes shows the preview, then fetches without asking."""
        mock_fetch.return_value = {
            "per_source": {"pmc": {"fetched": 2, "valid": 2}},
            "total_fetched": 2,
            "total_valid": 2,
            "total_incomplete": 0,
            "duplicates_removed": 0,
        }
        result = runner.invoke(
            cli,
            ["fetch", "--config-file", str(mock_config_file), "--dry-run", "--yes"]
            + ["--email", "test@example.com", "--out", str(tmp_path / "out")],
        )

        assert result.exit_code == 0, result.output
        assert "DRY-RUN PREVIEW" in result.output
        assert "Continue with fetch?" not in result.output
        mock_fetch.assert_called_once()
        assert mock_fetch.call_args.kwargs["expansion_plan"] is None

    @patch("text_fetch.fetch.unified_fetch")
    def test_refused_with_from_plan(
        self, mock_fetch: MagicMock, runner: CliRunner, tmp_path: Path
    ) -> None:
        """--from-plan with --dry-run and --yes would download without a preview."""
        plan = _write_plan(tmp_path / "plan.json")

        result = runner.invoke(
            cli,
            ["fetch", "--from-plan", str(plan), "--dry-run", "--yes"]
            + ["--email", "test@example.com", "--out", str(tmp_path / "out")],
        )

        assert result.exit_code == 2
        assert "--dry-run can't be used with --from-plan" in result.output
        mock_fetch.assert_not_called()


class TestUnifiedFetchExpansion:
    """fetch --expand end to end, with mocked Europe PMC and NCBI APIs (#5)."""

    BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    SEED = {"id": "111", "source": "MED", "pmid": "111", "pmcid": "PMC111"}

    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        config = {"author": "x", "sources": ["europepmc"]}
        (tmp_path / "search.json").write_text(json.dumps(config))

    def test_from_plan_tarball_only_removes_verified_xml(
        self, runner, tmp_path, expansion_apis
    ):
        import tarfile

        expansion_apis(0)
        plan = _write_plan(tmp_path / "plan.json")
        output = tmp_path / "out"
        kept = output / "europepmc" / "notes.txt"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"field notes")
        incomplete = kept.parent / "incomplete" / "old.xml"
        incomplete.parent.mkdir()
        incomplete.write_bytes(b"<article/>")
        legacy = output / "valid" / "legacy.xml"
        legacy.parent.mkdir()
        legacy.write_bytes(b"<article>legacy</article>")
        other = output / "pmc" / "valid" / "from-another-run.xml"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"<article>other</article>")
        archive = kept.parent / "result.tar.gz"
        result = runner.invoke(
            cli,
            _plan_fetch_args(
                plan,
                output,
                "--tarball-only",
                "--tarball-name",
                "europepmc/result.tar.gz",
            ),
        )
        assert result.exit_code == 0, result.output
        with tarfile.open(archive) as tar:
            assert (
                tar.extractfile("europepmc/incomplete/old.xml").read() == b"<article/>"
            )
            assert b"<article" in tar.extractfile("europepmc/valid/PMC1.xml").read()
            assert (
                tar.extractfile("valid/legacy.xml").read()
                == b"<article>legacy</article>"
            )
        assert not legacy.parent.exists()
        assert other.read_bytes() == b"<article>other</article>"
        assert not (kept.parent / "valid").exists()
        assert not incomplete.parent.exists()
        assert kept.read_bytes() == b"field notes"
        assert plan.is_file()

    @pytest.mark.parametrize("damage", ["write-error", "missing-member", "wrong-bytes"])
    def test_failed_final_archive_keeps_all_inputs_and_old_destination(
        self, runner, tmp_path, expansion_apis, monkeypatch, damage
    ):
        import io
        import tarfile

        from text_fetch.cli import _common

        expansion_apis(1)
        output = tmp_path / "o"
        output.mkdir()
        destination = output / "unified_corpus.tar.gz"
        with tarfile.open(destination, "w:gz") as old:
            old.addfile(tarfile.TarInfo("europepmc/valid/PMC1.xml"))
        previous = destination.read_bytes()
        embed = _common.embed_provenance

        def damaged_embed(path, config, provenance):
            if damage == "write-error":
                raise OSError("disk full")
            embed(path, config, provenance)
            with tarfile.open(path, "w:gz") as tar:
                raw = output / "europepmc/valid/PMC1.xml"
                tar.add(raw, arcname="europepmc/valid/PMC1.xml")
                if damage == "wrong-bytes":
                    changed = raw.read_bytes().replace(b"article", b"ARTICLE")
                    member = tarfile.TarInfo("europepmc/valid/PMC11.xml")
                    member.size = len(changed)
                    tar.addfile(member, io.BytesIO(changed))

        monkeypatch.setattr(_common, "embed_provenance", damaged_embed)
        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                "search.json",
                "--expand-references",
                "--out",
                str(output),
                "--email",
                "a@b.org",
                "--tarball-only",
            ],
        )
        assert result.exit_code == 1, result.output
        assert "Failed to create tarball" in result.output
        assert destination.read_bytes() == previous
        assert (output / "europepmc/valid/PMC1.xml").is_file()
        assert (output / "europepmc/valid/PMC11.xml").is_file()

    @pytest.mark.parametrize("retry_flag", ["--tarball", "--tarball-only"])
    def test_partial_from_plan_retry_preserves_previous_tarball(
        self, runner, tmp_path, expansion_apis, retry_flag
    ):
        apis = expansion_apis(1)
        plan = _write_plan(tmp_path / "plan.json")
        data = json.loads(plan.read_text())
        data["expanded_pmcids"] = ["PMC11"]
        plan.write_text(json.dumps(data))
        output = tmp_path / "out"
        args = _plan_fetch_args(plan, output, "--tarball-only")
        first = runner.invoke(cli, args)
        assert first.exit_code == 0, first.output
        archive = output / "europepmc_corpus.tar.gz"
        previous = archive.read_bytes()
        assert not list(output.rglob("*.xml"))

        apis.fail_lookup.add("PMC1")
        retry = runner.invoke(
            cli, _plan_fetch_args(plan, output, retry_flag, "--resume")
        )
        assert retry.exit_code == 1, retry.output
        assert "would lose 1 XML" in retry.output
        assert archive.read_bytes() == previous
        assert (output / "europepmc/valid/PMC11.xml").is_file()

    @pytest.mark.parametrize("target", ["plan.json", "europepmc/valid/PMC1.xml"])
    def test_custom_tarball_name_cannot_replace_a_fetch_input(
        self, runner, tmp_path, expansion_apis, target
    ):
        expansion_apis(0)
        plan = _write_plan(tmp_path / "plan.json")
        result = runner.invoke(
            cli,
            _plan_fetch_args(plan, tmp_path, "--tarball", "--tarball-name", target),
        )
        assert result.exit_code == 1, result.output
        assert "Destination is not a readable tarball" in result.output
        assert json.loads(plan.read_text())["seed_pmcids"] == ["PMC1"]
        assert b"<article" in (tmp_path / "europepmc/valid/PMC1.xml").read_bytes()

    def test_retry_after_cleanup_error_keeps_the_complete_archive(
        self, runner, tmp_path, expansion_apis, monkeypatch
    ):
        import tarfile

        expansion_apis(0)
        plan = _write_plan(tmp_path / "plan.json")
        output = tmp_path / "out"
        valid = output / "europepmc" / "valid"
        valid.mkdir(parents=True)
        (valid / "older.xml").write_bytes(b"<article>previous run</article>")
        (valid / "second.xml").write_bytes(b"<article>second</article>")
        args = _plan_fetch_args(plan, output, "--tarball-only")
        unlink = Path.unlink
        removed = []

        def fail_second_unlink(path, *args, **kwargs):
            if path.parent == valid and path.name in {"older.xml", "second.xml"}:
                if removed:
                    raise PermissionError("injected cleanup failure")
                removed.append(path)
            return unlink(path, *args, **kwargs)

        # Interrupt after deleting a member that the next fetch will not download.
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", fail_second_unlink)
            first = runner.invoke(cli, args)
        assert first.exit_code == 1, first.output
        assert "could not finish XML cleanup" in first.output
        assert len(removed) == 1 and not removed[0].exists()
        archive = output / "europepmc_corpus.tar.gz"
        previous = archive.read_bytes()
        with tarfile.open(archive) as tar:
            assert len([m for m in tar if m.name.endswith(".xml")]) == 3
        retry = runner.invoke(cli, _plan_fetch_args(plan, output, "--tarball"))
        assert retry.exit_code == 1, retry.output
        assert "would lose 1 XML" in retry.output
        assert archive.read_bytes() == previous

    def test_dry_run_then_yes_with_tarball_only(
        self, runner: CliRunner, tmp_path: Path, requests_mock
    ) -> None:
        """The plan stays at the top; the archive holds the europepmc folder.

        --tarball-only removes that folder but leaves folders this run
        didn't write.
        """
        import re
        import tarfile

        requests_mock.get(
            f"{self.BASE}/search",
            json={"hitCount": 1, "resultList": {"result": [self.SEED]}},
        )
        requests_mock.get(
            re.compile(r".*/references.*"),
            json={"hitCount": 0, "referenceList": {"reference": []}},
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text="<pmc-articleset><article><front><article-meta><title-group>"
            "<article-title>T</article-title></title-group></article-meta>"
            "</front></article></pmc-articleset>",
        )
        kept = tmp_path / "o" / "seeds" / "notes.txt"
        kept.parent.mkdir(parents=True)
        kept.write_text("not from this run")

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", "search.json", "--expand-references"]
            + ["--dry-run", "--tarball-only", "--email", "user@example.com"]
            + ["--out", "o"],
            input="y\n",
        )

        assert result.exit_code == 0, result.output
        assert "EXPANSION DRY-RUN PREVIEW" in result.output
        assert Path("o", ".expansion_plan.json").is_file()
        with tarfile.open(Path("o", "unified_corpus.tar.gz")) as archive:
            assert "europepmc/valid/PMC111.xml" in archive.getnames()
        assert not Path("o", "europepmc").exists()
        assert kept.is_file()

    @pytest.mark.parametrize("dry_run", [False, True], ids=["fetch", "dry-run"])
    def test_failed_search_exits_nonzero(
        self, runner: CliRunner, tmp_path: Path, requests_mock, dry_run: bool
    ) -> None:
        """A search outage is reported and fails the run, without a traceback."""
        requests_mock.get(f"{self.BASE}/search", status_code=500)

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", "search.json", "--expand-references"]
            + ["--email", "user@example.com", "--out", "o", "--yes"]
            + (["--dry-run"] if dry_run else []),
        )

        assert result.exit_code == 1, result.output
        assert isinstance(result.exception, SystemExit)
        assert "Europe PMC search failed" in result.output


class TestEuropepmcEmailRequired:
    """Europe PMC full text comes from NCBI, which needs an email (#17)."""

    @pytest.fixture(autouse=True)
    def _no_configured_email(self, monkeypatch, tmp_path: Path) -> None:
        """Hide any email set in the environment or a config file."""
        monkeypatch.delenv("NCBI_EMAIL", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)

    @pytest.mark.parametrize("flags", [[], ["--expand"]], ids=["plain", "expand"])
    @patch("text_fetch.fetch.unified_fetch")
    def test_unified_fetch_requires_email(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
        mock_config_file: Path,
        flags: list[str],
    ) -> None:
        """The europepmc source is refused without an email or a new workspace."""
        result = runner.invoke(
            cli,
            ["fetch", "--config-file", str(mock_config_file)]
            + ["--sources", "europepmc", *flags, "--out", str(tmp_path / "out")]
            + ["--workspace", str(tmp_path / "ws")],
        )

        assert result.exit_code == 2
        assert "NCBI email required" in result.output
        mock_fetch.assert_not_called()
        assert not (tmp_path / "ws").exists()

    @patch("text_fetch.fetch.unified_fetch")
    def test_from_plan_requires_email(
        self, mock_fetch: MagicMock, runner: CliRunner, tmp_path: Path
    ) -> None:
        """A plan is refused without an email, before its summary and prompt."""
        plan = _write_plan(tmp_path / "plan.json")

        result = runner.invoke(
            cli, ["fetch", "--from-plan", str(plan), "--out", str(tmp_path / "out")]
        )

        assert result.exit_code == 2
        assert "NCBI email required" in result.output
        assert "LOADING EXPANSION PLAN" not in result.output
        mock_fetch.assert_not_called()

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_europepmc_command_requires_email(
        self, mock_fetch: MagicMock, runner: CliRunner, tmp_path: Path
    ) -> None:
        """europepmc fetch is refused without an email too."""
        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--author", "x", "--out", str(tmp_path / "out")],
        )

        assert result.exit_code == 2
        assert "NCBI email required" in result.output
        mock_fetch.assert_not_called()

    def test_unified_fetch_downloads_with_email(
        self, runner: CliRunner, tmp_path: Path, requests_mock
    ) -> None:
        """The run from the issue: 3 articles found and now 3 downloaded."""
        hits = [
            {"id": str(n), "source": "MED", "pmcid": f"PMC{n}", "doi": f"10.1/{n}"}
            for n in (1, 2, 3)
        ]
        requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={"hitCount": 3, "resultList": {"result": hits}},
        )
        efetch = requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text="<pmc-articleset><article><front><article-meta><title-group>"
            "<article-title>T</article-title></title-group></article-meta>"
            "</front></article></pmc-articleset>",
        )
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "x", "sources": ["europepmc"]}))

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", str(config), "--email", "user@example.com"]
            + ["--out", str(tmp_path / "out")],
        )

        assert result.exit_code == 0, result.output
        assert "Total fetched: 3" in result.output
        assert efetch.call_count == 3


class TestDryRunReport:
    """The unified dry-run report shows incomplete expansion lists."""

    @pytest.mark.parametrize(("failed", "shown"), [(0, False), (2, True)])
    def test_lookup_failures_shown(self, capsys, failed: int, shown: bool) -> None:
        """A warning appears only when some lists failed to load in full."""
        from text_fetch.cli.fetch import _display_dry_run_report

        stats = {
            "expansion_result": {
                "seed_stats": {"articles_found": 1, "with_pmcid": 1},
                "expansion_config": {},
                "seed_coverage": {},
                "expansion_stats": {"total_unique": 5, "lookup_failed": failed},
            }
        }

        _display_dry_run_report(stats, "out", True, False)

        out = capsys.readouterr().out
        assert ("2 citation/reference lists failed to load" in out) is shown


class TestExpansionLookupFailureReported:
    """Citation/reference lists that fail to load are reported (#2)."""

    BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    SEED = {"id": "111", "source": "MED", "pmid": "111", "pmcid": "PMC111"}

    def _mock(self, requests_mock, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        requests_mock.get(
            f"{self.BASE}/search",
            json={"hitCount": 1, "resultList": {"result": [self.SEED]}},
        )
        requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            text="<pmc-articleset><article><front><article-meta><title-group>"
            "<article-title>T</article-title></title-group></article-meta>"
            "</front></article></pmc-articleset>",
        )
        # Every references request fails
        requests_mock.get(f"{self.BASE}/MED/111/references", status_code=404)

    def test_europepmc_fetch_warns_when_every_list_fails(
        self, runner: CliRunner, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """Nothing expanded because every list failed: the run says so."""
        self._mock(requests_mock, monkeypatch, tmp_path)

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                ["europepmc", "fetch", "--query", "x", "--expand-references"]
                + ["--email", "user@example.com", "--out", "o", "--yes"],
            )
            manifest = json.loads(Path("o", "expansion_manifest.json").read_text())

        assert result.exit_code == 0, result.output
        assert "1 citation/reference lists failed to load" in result.output
        # Recorded on disk too, for unattended runs that don't read stdout
        assert manifest["id_issues"]["lookup_failed_count"] == 1

    def test_unified_fetch_warns_when_every_list_fails(
        self, runner: CliRunner, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """The unified fetch summary warns too, without --dry-run."""
        self._mock(requests_mock, monkeypatch, tmp_path)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "x", "sources": ["europepmc"]}))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                ["fetch", "--config-file", str(config), "--expand-references"]
                + ["--email", "user@example.com", "--out", "o", "--yes"],
            )

        assert result.exit_code == 0, result.output
        assert "1 citation/reference lists failed to load" in result.output

    def test_from_plan_repeats_the_warning(
        self, runner: CliRunner, tmp_path: Path, requests_mock, monkeypatch
    ) -> None:
        """A plan made while lists failed says so when it is fetched later."""
        self._mock(requests_mock, monkeypatch, tmp_path)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "x", "sources": ["europepmc"]}))

        with runner.isolated_filesystem(temp_dir=tmp_path):
            dry = runner.invoke(
                cli,
                ["fetch", "--config-file", str(config), "--expand-references"]
                + ["--email", "user@example.com", "--out", "o", "--dry-run"],
                input="n\n",
            )
            result = runner.invoke(
                cli,
                ["fetch", "--from-plan", "o/.expansion_plan.json", "--out", "o2"]
                + ["--email", "user@example.com", "--yes"],
            )

        assert dry.exit_code == 0, dry.output
        assert result.exit_code == 0, result.output
        assert "1 citation/reference lists failed to load" in result.output


class TestFromPlanMalformedStats:
    """Odd plan stats never stop a --from-plan fetch."""

    @pytest.mark.parametrize(
        "stats",
        [
            None,
            {"expansion_stats": None},
            {"expansion_stats": []},
            {"expansion_stats": {"lookup_failed": "2"}},
            "x",
        ],
    )
    @patch("text_fetch.fetch.unified_fetch")
    def test_runs_without_warning(
        self, mock_fetch: MagicMock, runner: CliRunner, tmp_path: Path, stats
    ) -> None:
        """No crash and no warning for stats that aren't a proper count."""
        mock_fetch.return_value = {
            "total_fetched": 0,
            "total_valid": 0,
            "total_incomplete": 0,
            "total_errors": 0,
        }
        plan = tmp_path / "plan.json"
        plan.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.2",
                    "config_file": "test.json",
                    "query": "test",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["PMC1"],
                    "expanded_pmcids": [],
                    "stats": stats,
                }
            )
        )

        result = runner.invoke(
            cli,
            ["fetch", "--from-plan", str(plan), "--out", str(tmp_path / "o"), "-y"]
            + ["--email", "test@example.com"],
        )

        assert result.exit_code == 0, result.output
        assert "failed to load" not in result.output


class TestArxivFetchCommand:
    """Tests for arxiv fetch command."""

    @pytest.mark.parametrize(
        "unified", [False, True], ids=["arxiv-fetch", "unified-fetch"]
    )
    def test_update_after_search_outage(
        self, runner, tmp_path, mock_config_file, requests_mock, monkeypatch, unified
    ):
        from text_fetch.arxiv import ArxivClient
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "workspace")
        ws.update_source_record("arxiv", 5)
        previous = ws.manifest.source_records["arxiv"].last_fetch
        args = ["fetch", "--sources", "arxiv"] if unified else ["arxiv", "fetch"]
        args += [
            "--config-file",
            str(mock_config_file),
            "--out",
            str(tmp_path / "output"),
            "--workspace",
            str(ws.path),
            "--update",
            "--grobid-url",
            "http://grobid.test",
        ]
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        monkeypatch.setattr("time.sleep", lambda _: None)
        outage = requests_mock.get(ArxivClient.BASE_URL, status_code=503)

        failed = runner.invoke(cli, args)

        assert failed.exit_code == 1, failed.output
        assert "arXiv search failed" in failed.output and "503" in failed.output
        assert outage.call_count == 4
        workspace = Workspace.load(ws.path)
        assert workspace.manifest.source_records["arxiv"].last_fetch == previous
        stats = workspace.get_searches()[0].statistics
        assert stats["total_errors" if unified else "errors"] == 1

        requests_mock.get(
            ArxivClient.BASE_URL, text='<feed xmlns="http://www.w3.org/2005/Atom"/>'
        )
        recovered = runner.invoke(cli, args)

        assert recovered.exit_code == 0, recovered.output
        workspace = Workspace.load(ws.path)
        record = workspace.manifest.source_records["arxiv"]
        assert record.last_fetch > previous
        assert record.papers_fetched == 5
        stats = workspace.get_searches()[0].statistics
        assert stats["total_errors" if unified else "errors"] == 0

    @pytest.mark.parametrize(
        "body",
        [
            "<html>Temporarily unavailable</html>",
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            "<id>http://arxiv.org/api/errors#incorrect_id_format</id>"
            "<summary>Invalid identifier</summary></entry></feed>",
        ],
    )
    def test_invalid_search_response_is_a_failure(
        self, runner, tmp_path, requests_mock, body
    ):
        from text_fetch.arxiv import ArxivClient
        from text_fetch.workspace import Workspace

        requests_mock.get("http://grobid.test/api/isalive", text="true")
        requests_mock.get(ArxivClient.BASE_URL, text=body)
        result = runner.invoke(
            cli,
            [
                "arxiv",
                "fetch",
                "--query",
                "cat:cs.AI",
                "--out",
                str(tmp_path),
                "--workspace",
                str(tmp_path),
                "--update",
                "--grobid-url",
                "http://grobid.test",
            ],
        )
        assert result.exit_code == 1, result.output
        assert "arXiv search failed" in result.output
        assert Workspace.load(tmp_path).get_source_record("arxiv") is None
        assert requests_mock.call_count == 2

    def test_arxiv_requires_query_or_config(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """Fails without query or config."""
        result = runner.invoke(
            cli,
            ["arxiv", "fetch", "--out", str(tmp_path / "output")],
        )

        assert result.exit_code != 0

    @patch("text_fetch.arxiv.fetch_arxiv")
    def test_arxiv_fetch_with_query(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches with query."""
        mock_fetch.return_value = {
            "articles_found": 10,
            "pdfs_downloaded": 10,
            "converted": 8,
            "valid": 8,
            "incomplete": 0,
            "errors": 2,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "arxiv",
                    "fetch",
                    "--query",
                    'au:"hlavacek"',
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0


class TestChemrxivFetchCommand:
    """Tests for chemrxiv fetch command."""

    @patch("text_fetch.chemrxiv.fetch_chemrxiv")
    def test_chemrxiv_fetch_by_term(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches by search term."""
        mock_fetch.return_value = {
            "articles_found": 5,
            "pdfs_downloaded": 5,
            "converted": 4,
            "valid": 4,
            "incomplete": 0,
            "errors": 1,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "chemrxiv",
                    "fetch",
                    "--term",
                    "catalysis",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 1
        assert "1 ChemRxiv item(s) failed" in result.output


class TestMedrxivFetchCommand:
    """Tests for medrxiv fetch command."""

    @patch("text_fetch.biorxiv.fetch_medrxiv")
    def test_medrxiv_fetch_by_days(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Fetches by recent days."""
        mock_fetch.return_value = {
            "articles_found": 10,
            "jats_direct": 8,
            "pdf_converted": 2,
            "valid": 9,
            "incomplete": 1,
            "errors": 0,
        }

        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(
                cli,
                [
                    "medrxiv",
                    "fetch",
                    "--days",
                    "7",
                    "--out",
                    "./output",
                ],
            )

        assert result.exit_code == 0
        mock_fetch.assert_called_once()


class TestVersionCommand:
    """Tests for version display."""

    def test_version_option(self, runner: CliRunner) -> None:
        """--version shows version."""
        result = runner.invoke(cli, ["--version"])

        assert result.exit_code == 0
        assert "text-fetch" in result.output


class TestHelpCommand:
    """Tests for help display."""

    def test_help_option(self, runner: CliRunner) -> None:
        """--help shows help."""
        result = runner.invoke(cli, ["--help"])

        assert result.exit_code == 0
        assert "Acquire scientific literature" in result.output

    def test_subcommand_help(self, runner: CliRunner) -> None:
        """Subcommand --help shows subcommand help."""
        result = runner.invoke(cli, ["pmc", "--help"])

        assert result.exit_code == 0
        assert "PubMed Central" in result.output

    def test_fetch_help(self, runner: CliRunner) -> None:
        """fetch --help shows fetch command help."""
        result = runner.invoke(cli, ["fetch", "--help"])

        assert result.exit_code == 0
        assert "--config-file" in result.output


class TestFetchExpansionSettings:
    """The config's expansion settings are used, flags override them, and
    the archive records what was run (#25)."""

    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path: Path, requests_mock) -> None:
        """Run in tmp_path, with every unmocked request refused."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)

    @staticmethod
    def _config(**fields) -> str:
        Path("search.json").write_text(
            json.dumps({"author": "x", "sources": ["europepmc"], **fields})
        )
        return "search.json"

    @pytest.mark.parametrize(
        ("flags", "expected"),
        [
            ([], (False, True, 3, 9)),
            (["--expand-references"], (True, True, 3, 9)),
            (["--expansion-depth", "1", "--max-expansion", "4"], (False, True, 1, 4)),
            (["--max-expansion", "all"], (False, True, 3, None)),
            (["--no-expand"], (False, False, 3, 9)),
        ],
        ids=["config", "flag-adds-references", "flags-override", "max-all", "off"],
    )
    @patch("text_fetch.fetch.unified_fetch")
    def test_flags_override_the_config(
        self,
        mock_fetch: MagicMock,
        runner: CliRunner,
        flags: list[str],
        expected: tuple,
    ) -> None:
        """unified_fetch gets the config with the effective settings."""
        mock_fetch.return_value = {
            "per_source": {},
            "total_fetched": 0,
            "total_valid": 0,
            "total_incomplete": 0,
            "duplicates_removed": 0,
        }
        config = self._config(expand_citations=True, expansion_depth=3, max_expansion=9)

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", config, "--email", "a@b.org", "--out", "o"]
            + flags,
        )

        assert result.exit_code == 0, result.output
        search_config = mock_fetch.call_args.kwargs["config"]
        assert (
            search_config.expand_references,
            search_config.expand_citations,
            search_config.expansion_depth,
            search_config.max_expansion,
        ) == expected

    def test_no_expand_with_expand_is_refused(self, runner: CliRunner) -> None:
        """--no-expand and an expansion flag contradict each other."""
        result = runner.invoke(
            cli,
            ["fetch", "--config-file", self._config(), "--expand", "--no-expand"]
            + ["--email", "a@b.org", "--out", "o"],
        )

        assert result.exit_code == 2
        assert "--no-expand can't be used with --expand" in result.output

    def test_zero_depth_is_refused(self, runner: CliRunner) -> None:
        """--expansion-depth 0 would expand nothing, so it's a usage error."""
        result = runner.invoke(
            cli,
            ["fetch", "--config-file", self._config(), "--expand"]
            + ["--expansion-depth", "0", "--email", "a@b.org", "--out", "o"],
        )

        assert result.exit_code == 2
        assert "--expansion-depth" in result.output

    def test_archive_replays_the_expansion(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        """--from-tarball repeats the expansion the archive was made with."""
        from text_fetch.common import extract_search_config_from_tarball

        apis = expansion_apis()
        first = runner.invoke(
            cli,
            ["fetch", "--config-file", self._config(), "--expand-references"]
            + ["--max-expansion", "7", "--email", "a@b.org", "--out", "o"]
            + ["--tarball"],
        )
        embedded = extract_search_config_from_tarball(Path("o/unified_corpus.tar.gz"))
        apis.downloads.clear()
        second = runner.invoke(
            cli,
            ["fetch", "--from-tarball", "o/unified_corpus.tar.gz"]
            + ["--email", "a@b.org", "--out", "o2"],
        )

        assert first.exit_code == 0, first.output
        assert second.exit_code == 0, second.output
        assert embedded is not None
        assert embedded["expand_references"] is True
        assert embedded["max_expansion"] == 7
        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        assert Path("o2", "europepmc", "valid", "PMC11.xml").is_file()


class TestDryRunThenFetch:
    """Confirming a dry run fetches the plan it showed (#25)."""

    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        config = {"author": "x", "sources": ["europepmc"]}
        Path("search.json").write_text(json.dumps(config))

    def test_search_and_expansion_run_once(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        """Answering y fetches the plan without searching or expanding again."""
        apis = expansion_apis()
        preview = runner.invoke(
            cli,
            ["fetch", "--config-file", "search.json", "--expand-references"]
            + ["--dry-run", "--email", "a@b.org", "--out", "preview"],
            input="n\n",
        )
        one_dry_run = len(apis.expansion_requests())

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", "search.json", "--expand-references"]
            + ["--dry-run", "--email", "a@b.org", "--out", "o"],
            input="y\n",
        )

        assert preview.exit_code == 0, preview.output
        assert result.exit_code == 0, result.output
        assert len(apis.expansion_requests()) == 2 * one_dry_run
        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        assert "Total fetched: 3" in result.output
        assert "Expanded papers without a PMCID (not downloadable): 2" in result.output
        plan = json.loads(Path("o", ".expansion_plan.json").read_text())
        assert plan["fetched_at"] is not None


class TestExpansionResumeCommand:
    """fetch --expand and fetch --from-plan resume an interrupted fetch (#10)."""

    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path: Path) -> None:
        from text_fetch.checkpoint import FetchCheckpoint

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(FetchCheckpoint, "should_save", lambda self: True)
        config = {"author": "x", "sources": ["europepmc"]}
        Path("search.json").write_text(json.dumps(config))

    ARGS = ["fetch", "--config-file", "search.json", "--expand-references"]
    ARGS += ["--email", "a@b.org", "--out", "o"]

    def test_expand_resumes_from_the_saved_plan(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        """--resume fetches only the rest, without expanding again."""
        apis = expansion_apis(n_references=3)
        apis.fail_at = "PMC12"
        interrupted = runner.invoke(cli, self.ARGS)
        apis.fail_at = None
        apis.downloads.clear()
        before = len(apis.expansion_requests())

        result = runner.invoke(cli, [*self.ARGS, "--resume"])

        assert interrupted.exit_code != 0
        assert result.exit_code == 0, result.output
        assert apis.downloads == ["PMC12", "PMC13"]
        assert len(apis.expansion_requests()) == before
        assert "Used the saved expansion plan" in result.output

    def test_dry_run_with_resume_shows_the_saved_plan(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        """A dry run with --resume previews the saved plan instead of expanding."""
        apis = expansion_apis()
        first = runner.invoke(cli, [*self.ARGS, "--dry-run"], input="n\n")
        before = len(apis.expansion_requests())

        result = runner.invoke(cli, [*self.ARGS, "--dry-run", "--resume"], input="n\n")

        assert first.exit_code == 0, first.output
        assert result.exit_code == 0, result.output
        assert len(apis.expansion_requests()) == before
        assert "SAVED EXPANSION PLAN USED (--resume)" in result.output
        assert "With a PMCID (downloadable): 2" in result.output

    def test_from_plan_resumes(self, runner: CliRunner, expansion_apis) -> None:
        """--from-plan --resume skips the papers saved before the interruption."""
        apis = expansion_apis()
        plan = Path("plan.json")
        plan.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.2",
                    "config_file": "search.json",
                    "query": "x",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["PMC1"],
                    "expanded_pmcids": ["PMC11", "PMC12"],
                }
            )
        )
        args = ["fetch", "--from-plan", "plan.json", "--email", "a@b.org"]
        args += ["--out", "o", "--yes"]
        apis.fail_at = "PMC12"
        interrupted = runner.invoke(cli, args)
        apis.fail_at = None
        apis.downloads.clear()

        result = runner.invoke(cli, [*args, "--resume"])

        assert interrupted.exit_code != 0
        assert result.exit_code == 0, result.output
        assert apis.downloads == ["PMC12"]
        # Done: a later --resume of a fetch that saved this plan searches again
        assert json.loads(plan.read_text())["fetched_at"] is not None


class TestEuropepmcExpansionResume:
    """europepmc fetch --expand resumes its expanded papers on their own."""

    def test_capped_keyword_search_selects_same_seeds_with_expansion(
        self, runner, tmp_path, expansion_apis, requests_mock
    ):
        import re
        from urllib.parse import parse_qs, urlsplit

        apis = expansion_apis(0)

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            hit = {"id": "2", "source": "MED", "pmcid": "PMC2"}
            hits = [hit] if "HAS_FT:Y" in query else [{"id": "1", "source": "MED"}, hit]
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        requests_mock.get(re.compile(r"/search.*keyword", re.I), json=search)

        base = [
            "europepmc",
            "fetch",
            "--keyword",
            "keyword",
            "--email",
            "a@b.org",
            "--max-results",
            "1",
        ]
        for directory, options in [
            ("single", []),
            ("graph", ["--expand-references", "--yes"]),
        ]:
            result = runner.invoke(
                cli, [*base, "--out", str(tmp_path / directory), *options]
            )
            assert result.exit_code == 0, result.output
        assert apis.downloads == ["PMC2", "PMC2"]

    @pytest.mark.parametrize("workspace", [False, True])
    @pytest.mark.parametrize("seeds", [["--query", "x"], ["--pmcid", "1"]])
    def test_expanded_papers_resume_from_their_checkpoint(
        self, runner, tmp_path, monkeypatch, expansion_apis, workspace, seeds
    ):
        """The second run skips the graph, all seeds, and completed expanded papers."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        apis = expansion_apis(n_references=3)
        args = ["europepmc", "fetch", *seeds, "--expand-references"]
        args += ["--email", "a@b.org", "--out", "o", "--yes"]
        root = Path("o")
        if workspace:
            root = Path("ws")
            args += ["--workspace", str(root)]
        plan = root / ".expansion_plan.json"

        apis.fail_at = "PMC12"
        interrupted = runner.invoke(cli, args)
        assert interrupted.exit_code != 0, interrupted.output
        assert apis.downloads == ["PMC1", "PMC11"]
        assert json.loads(plan.read_text())["fetched_at"] is None
        assert len(list((root / ".text-fetch").glob("checkpoint-*.json"))) == 2

        graph_requests = apis.expansion_requests()
        assert graph_requests
        apis.fail_at = None
        apis.downloads.clear()
        apis.fail_lookup = {"PMC1", "PMC11"}  # Completed IDs no longer need metadata.
        apis.references.clear()  # A fresh graph would lose the two remaining papers.
        resumed = runner.invoke(cli, [*args, "--resume"])

        assert resumed.exit_code == 0, resumed.output
        assert apis.downloads == ["PMC12", "PMC13"]
        assert apis.expansion_requests() == graph_requests
        assert json.loads(plan.read_text())["fetched_at"]
        assert not list((root / ".text-fetch").glob("checkpoint-*.json"))
        assert sorted(p.stem for p in (root / "valid").glob("*.xml")) == [
            "PMC1",
            "PMC11",
            "PMC12",
            "PMC13",
        ]

    @pytest.mark.parametrize("next_cursor", [None, "*", "more"])
    def test_incomplete_seed_search_never_saves_a_partial_plan(
        self, runner, tmp_path, monkeypatch, requests_mock, next_cursor
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        search = requests_mock.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            json={
                "hitCount": 5,
                "nextCursorMark": next_cursor,
                "resultList": {
                    "result": [{"id": "1", "source": "MED", "pmcid": "PMC1"}]
                },
            },
        )
        result = runner.invoke(
            cli,
            [
                "europepmc",
                "fetch",
                "--query",
                "x",
                "--expand",
                "--out",
                str(tmp_path),
                "--email",
                "user@example.com",
            ],
        )
        assert result.exit_code == 1
        assert "Europe PMC search ended" in result.output
        assert search.call_count == (2 if next_cursor == "more" else 1)
        assert not (tmp_path / ".expansion_plan.json").exists()


class TestEuropepmcCommandUpdate:
    """`text-fetch europepmc fetch --update` with expansion (#21)."""

    SEARCH = {
        "query": "x",
        "expand_references": True,
        "expand_citations": False,
        "depth": 1,
        "max_expansion": None,
        "max_results": 0,
    }

    def test_expansion_seed_search_filters_on_full_text_date(
        self,
        runner: CliRunner,
        tmp_path: Path,
        expansion_apis,
        set_update_date,
        monkeypatch,
    ) -> None:
        """One seed search uses this configuration’s update window."""
        from urllib.parse import parse_qs, urlsplit

        from text_fetch.workspace import Workspace

        monkeypatch.setenv("HOME", str(tmp_path))
        apis = expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", self.SEARCH)

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--query", "x", "--expand-references"]
            + ["--email", "user@example.com", "--out", str(tmp_path / "o")]
            + ["--workspace", str(ws.path), "--update"],
        )

        assert result.exit_code == 0, result.output
        queries = [
            parse_qs(urlsplit(url).query)["query"][0]
            for url in apis.expansion_requests()
            if "/search" in url
        ]
        assert queries == ["(x) AND FT_CDATE:[2025-05-25 TO *]"]

    def test_update_date_waits_for_the_expanded_papers(
        self,
        runner: CliRunner,
        tmp_path: Path,
        expansion_apis,
        set_update_date,
        monkeypatch,
    ) -> None:
        """A failed expanded paper keeps the old date, so an update finds it.

        The seeds' search alone doesn't set the date (#22).
        """
        from text_fetch.workspace import Workspace

        monkeypatch.setenv("HOME", str(tmp_path))
        apis = expansion_apis()
        apis.fail_lookup = {"PMC12"}
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", self.SEARCH)
        args = ["europepmc", "fetch", "--query", "x", "--expand-references"]
        args += ["--email", "user@example.com", "--out", str(tmp_path / "o")]
        args += ["--workspace", str(ws.path), "--update"]

        failed = runner.invoke(cli, args)

        assert failed.exit_code == 0, failed.output
        assert apis.downloads == ["PMC1", "PMC11"]
        workspace = Workspace.load(ws.path)
        assert workspace.get_last_fetch_date("europepmc") == "2025-06-01"

        apis.fail_lookup.clear()
        result = runner.invoke(cli, args)

        assert result.exit_code == 0, result.output
        since = Workspace.load(ws.path).get_last_fetch_date("europepmc")
        assert since is not None and since > "2025-06-01"

    @pytest.mark.parametrize(
        "failure", ["seed-search", "citation-list", "pmid-lookup", "cancelled"]
    )
    def test_incomplete_expansion_tracks_remaining_work(
        self,
        runner: CliRunner,
        tmp_path: Path,
        expansion_apis,
        set_update_date,
        monkeypatch,
        requests_mock,
        failure: str,
    ) -> None:
        """An incomplete scan keeps its date; failed graph lists queue their seeds."""
        import re

        from text_fetch.workspace import Workspace

        monkeypatch.setenv("HOME", str(tmp_path))
        apis = expansion_apis()
        args = ["europepmc", "fetch", "--query", "x", "--expand-references"]
        args += ["--email", "user@example.com", "--out", str(tmp_path / "o")]
        if failure == "seed-search":
            apis.fail_seed_searches = {1}
        elif failure == "citation-list":
            requests_mock.get(re.compile(r".*/references.*"), status_code=404)
        elif failure == "pmid-lookup":
            apis.fail_pmid_lookup = True
        else:
            args.append("--dry-run")
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", self.SEARCH)

        result = runner.invoke(
            cli, [*args, "--workspace", str(ws.path), "--update"], input="n\n"
        )

        record = Workspace.load(ws.path).get_source_record("europepmc")
        assert record is not None
        if failure in ("citation-list", "pmid-lookup"):
            assert result.exit_code == 0, result.output
            assert record.last_fetch[:10] > "2025-06-01"
            assert list(record.expansion_retries.values()) == [["PMC1"]]
        else:
            assert record.last_fetch[:10] == "2025-06-01"
        if failure == "seed-search":
            assert result.exit_code == 1, result.output
            assert "Europe PMC search failed" in result.output
            assert not apis.downloads
        elif failure == "cancelled":
            # A declined dry run downloads nothing, not even the seeds (#70)
            assert result.exit_code == 0, result.output
            assert "Fetch cancelled." in result.output
            assert not apis.downloads
        else:
            assert result.exit_code == 0, result.output
            assert apis.downloads[:1] == ["PMC1"]
