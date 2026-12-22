"""Tests for the agent-ready CLI: --json, --dry-run, --yes, caps, offline (#70)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner, Result

from text_fetch.arxiv import ArxivClient
from text_fetch.chemrxiv import ChemrxivClient
from text_fetch.cli import cli
from text_fetch.cli._agent import EXIT_CODES, OFFLINE_ENV_VARS
from text_fetch.ncbi import NCBIClient
from text_fetch.osti import OstiClient

_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_BIORXIV = "https://api.biorxiv.org/details"
_JATS = (
    "<article><front><article-meta><title-group><article-title>T"
    "</article-title></title-group></article-meta></front>"
    "<body><p>Text.</p></body></article>"
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_rate_limit) -> None:
    """An empty working directory and home, online, with no NCBI settings."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in (*OFFLINE_ENV_VARS, "NCBI_EMAIL", "NCBI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def doc(result: Result) -> dict[str, Any]:
    """The JSON result on stdout, which must be a single line."""
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 1, f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    document = json.loads(lines[0])
    assert isinstance(document, dict)
    return document


def error(result: Result) -> dict[str, Any]:
    """The JSON error on the last line of stderr."""
    document = json.loads(result.stderr.strip().splitlines()[-1])
    assert isinstance(document, dict)
    assert document["ok"] is False
    assert result.exit_code == document["error"]["exit_code"]
    return document


def _search_config(**fields: Any) -> str:
    path = Path("search.json")
    path.write_text(json.dumps({"keywords": ["ebola"], **fields}))
    return str(path)


def _epmc_hits(total: int = 12) -> dict[str, Any]:
    return {
        "hitCount": total,
        "resultList": {
            "result": [
                {
                    "id": "1",
                    "source": "MED",
                    "pmid": "1",
                    "pmcid": "PMC1",
                    "doi": "10.1/1",
                    "title": "Ebola vaccines",
                }
            ]
        },
    }


def _mock_pubmed(requests_mock, count: int = 250) -> None:
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"count": str(count), "idlist": ["11"]}},
    )
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esummary.fcgi",
        json={
            "result": {
                "uids": ["11"],
                "11": {
                    "title": "Paper 11",
                    "pubtype": [],
                    "articleids": [{"idtype": "pmc", "value": "PMC11"}],
                },
            }
        },
    )


def _listing(total: int) -> dict[str, Any]:
    return {
        "collection": [
            {
                "doi": "10.1101/2024.01.15.1",
                "title": "A preprint",
                "authors": "Smith, J.",
                "abstract": "",
                "category": "bioinformatics",
                "date": "2024-01-15",
                "version": "1",
            }
        ],
        "messages": [{"status": "ok", "count": "1", "total": str(total)}],
    }


def _no_downloads(requests_mock) -> None:
    """Only search APIs were asked, never a full-text or PDF download."""
    for request in requests_mock.request_history:
        assert "efetch" not in request.url, request.url
        assert "/pdf" not in request.url, request.url


class TestEnvelope:
    def test_result_is_one_json_line_without_human_text(
        self, runner: CliRunner
    ) -> None:
        result = runner.invoke(cli, ["workspace", "init", "ws", "--json"])

        assert result.exit_code == 0, result.output
        document = doc(result)
        assert document["schema_version"] == 1
        assert document["command"] == "workspace init"
        assert document["ok"] is True
        assert document["name"] == "ws"
        assert Path(document["path"]) == Path("ws").resolve()
        assert document["warnings"] == []
        assert "Initialized" not in result.stdout

    @pytest.mark.parametrize(
        ("args", "command"),
        [
            (["biorxiv", "fetch", "--days", "soon", "--out", "o"], "biorxiv fetch"),
            (["fetch", "--bogus", "--out", "o"], "fetch"),
            (["arxiv", "fetch", "--max-papers", "lots", "--out", "o"], "arxiv fetch"),
            (["europepmc", "fetch", "--query", "x"], "europepmc fetch"),
        ],
        ids=["bad-value", "unknown-option", "bad-cap", "missing-option"],
    )
    def test_usage_error_is_json_on_stderr(
        self, runner: CliRunner, args: list[str], command: str
    ) -> None:
        result = runner.invoke(cli, [*args, "--json"])

        assert result.exit_code == 2
        assert result.stdout == ""
        document = error(result)
        assert document["error"]["code"] == "usage_error"
        assert document["command"] == command

    def test_errors_stay_human_without_json(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["biorxiv", "fetch", "--days", "x", "--out", "o"])

        assert result.exit_code == 2
        assert "Error:" in result.output
        assert "{" not in result.output

    def test_exit_codes_are_stable(self) -> None:
        assert EXIT_CODES == {
            "error": 1,
            "usage_error": 2,
            "cap_required": 2,
            "not_found": 3,
            "offline_mode": 6,
            "rate_limited": 9,
            "auth_required": 10,
            "network_error": 11,
            "confirmation_required": 8,
            "interrupted": 130,
        }


def _online_commands(tmp: Path) -> dict[str, list[str]]:
    (tmp / "storage").mkdir(exist_ok=True)
    from text_fetch.workspace import Workspace

    if not (tmp / "ws").exists():
        Workspace.init(tmp / "ws")
    config = _search_config(sources=["europepmc"])
    email = ["--email", "a@b.org"]
    return {
        "fetch": ["fetch", "--config-file", config, *email, "--out", "o"],
        "pmc-fetch": ["pmc", "fetch", "--query", "x", *email, "--out", "o"],
        "pmc-sync": ["pmc", "sync", "--storage", "storage"],
        "pmc-import": ["pmc", "import", "--storage", "storage"],
        "europepmc": ["europepmc", "fetch", "--query", "x", *email, "--out", "o"],
        "biorxiv": ["biorxiv", "fetch", "--days", "3", "--out", "o"],
        "medrxiv": ["medrxiv", "fetch", "--days", "3", "--out", "o"],
        "arxiv": ["arxiv", "fetch", "--query", "x", "--out", "o"],
        "chemrxiv": ["chemrxiv", "fetch", "--term", "x", "--out", "o"],
        "osti": ["osti", "fetch", "--query", "x", "--out", "o"],
        "workspace-update": ["workspace", "update", "ws"],
    }


_ONLINE = [
    "fetch",
    "pmc-fetch",
    "pmc-sync",
    "pmc-import",
    "europepmc",
    "biorxiv",
    "medrxiv",
    "arxiv",
    "chemrxiv",
    "osti",
    "workspace-update",
]


class TestOffline:
    @pytest.mark.parametrize("command", _ONLINE)
    @pytest.mark.parametrize(
        "trigger",
        ["--offline", *(f"{name}=1" for name in OFFLINE_ENV_VARS)],
    )
    def test_online_commands_fail_fast(
        self,
        runner: CliRunner,
        tmp_path: Path,
        requests_mock,
        monkeypatch: pytest.MonkeyPatch,
        command: str,
        trigger: str,
    ) -> None:
        args = _online_commands(tmp_path)[command]
        if trigger.startswith("--"):
            args = [*args, trigger]
        else:
            name, value = trigger.split("=")
            monkeypatch.setenv(name, value)

        result = runner.invoke(cli, [*args, "--json"])

        assert result.exit_code == 6, result.output
        document = error(result)
        assert document["error"]["code"] == "offline_mode"
        assert document["error"]["reason"] == trigger
        assert not requests_mock.request_history
        assert not Path("o").exists()

    def test_human_mode_names_the_cause(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")

        result = runner.invoke(cli, ["biorxiv", "fetch", "--days", "3", "--out", "o"])

        assert result.exit_code == 6
        assert "offline mode is on (HF_HUB_OFFLINE=1)" in result.output

    @pytest.mark.parametrize("value", ["0", "", "false"])
    def test_falsy_env_values_stay_online(
        self,
        runner: CliRunner,
        requests_mock,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        requests_mock.get(
            f"{_BIORXIV}/biorxiv/2024-01-01/2024-01-31/0", json=_listing(5)
        )

        result = runner.invoke(
            cli,
            ["biorxiv", "fetch", "--start-date", "2024-01-01"]
            + ["--end-date", "2024-01-31", "--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        assert doc(result)["sources"]["biorxiv"]["matched"] == 5

    def test_local_commands_work_offline(
        self,
        runner: CliRunner,
        tmp_path: Path,
        requests_mock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """corpus import, tarball, status and a workspace dry run stay usable."""
        for name in OFFLINE_ENV_VARS:
            monkeypatch.setenv(name, "1")
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "a.md").write_text("# Title\n\nSome text.\n")
        (docs / "empty.txt").write_text("")
        articles = tmp_path / "articles"
        articles.mkdir()
        (articles / "article.xml").write_text(_JATS)
        _online_commands(tmp_path)

        imported = runner.invoke(
            cli, ["corpus", "import", str(docs), "--out", "c.tar", "--json"]
        )
        archived = runner.invoke(
            cli,
            ["tarball", "create", "-d", str(articles), "-o", "a.tar.gz"]
            + ["--include-incomplete"],
        )
        status = runner.invoke(cli, ["workspace", "status", "ws", "--json"])
        planned = runner.invoke(
            cli, ["workspace", "update", "ws", "--dry-run", "--json"]
        )
        mirror = runner.invoke(cli, ["pmc", "status", "--storage", "storage", "--json"])

        assert imported.exit_code == 0, imported.output
        result = doc(imported)
        assert (result["imported"], result["skipped"]) == (1, 1)
        assert result["issues"] == [
            {
                "path": "empty.txt",
                "status": "skipped",
                "reason": "no body text",
                "detail": "Document has no body text",
            }
        ]
        assert result["outputs"] == ["c.tar"]
        assert archived.exit_code == 0, archived.output
        assert status.exit_code == 0 and doc(status)["total_valid"] == 0
        # No searches to repeat is a failure, but not an offline one
        assert error(planned)["error"]["code"] == "error"
        assert doc(mirror)["manifest_exists"] is False
        assert not requests_mock.request_history


class TestCaps:
    @patch("text_fetch.fetch.unified_fetch")
    def test_json_fetch_needs_a_cap(self, mock_fetch, runner: CliRunner) -> None:
        config = _search_config(
            sources=["europepmc", "biorxiv"],
            source_options={"biorxiv": {"max_results": 10}},
        )

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", config, "--email", "a@b.org"]
            + ["--out", "o", "--json"],
        )

        assert result.exit_code == 2
        document = error(result)
        assert document["error"]["code"] == "cap_required"
        # The config caps bioRxiv but not Europe PMC
        assert document["error"]["uncapped"] == ["europepmc"]
        mock_fetch.assert_not_called()

    @pytest.mark.parametrize(
        ("config", "options"),
        [
            ({}, ["--max-papers", "all"]),
            ({}, ["--max-results", "25"]),
            ({"max_results_per_source": 5}, []),
        ],
        ids=["all", "number", "config"],
    )
    @patch("text_fetch.fetch.unified_fetch")
    def test_explicit_cap_fetches(
        self, mock_fetch, runner: CliRunner, config: dict, options: list[str]
    ) -> None:
        mock_fetch.return_value = {
            "per_source": {"europepmc": {"articles_found": 5, "valid": 5}},
            "total_fetched": 5,
            "total_valid": 5,
            "total_incomplete": 0,
            "duplicates_removed": 0,
        }
        path = _search_config(sources=["europepmc"], **config)

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", path, "--email", "a@b.org", "--out", "o"]
            + [*options, "--json"],
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        assert document["dry_run"] is False
        assert document["sources"]["europepmc"]["selected"] == 5
        assert document["totals"]["valid"] == 5
        assert document["output"] == {"dir": "o", "workspace": None}
        mock_fetch.assert_called_once()

    @patch("text_fetch.fetch.unified_fetch")
    def test_expansion_needs_its_own_cap(self, mock_fetch, runner: CliRunner) -> None:
        path = _search_config(sources=["europepmc"], max_results_per_source=5)
        args = ["fetch", "--config-file", path, "--email", "a@b.org", "--out", "o"]

        result = runner.invoke(cli, [*args, "--expand", "--json"])

        assert error(result)["error"]["uncapped"] == ["expansion"]
        assert "--max-expansion" in error(result)["error"]["message"]
        mock_fetch.assert_not_called()

    @pytest.mark.parametrize(
        "args",
        [
            ["europepmc", "fetch", "--query", "x", "--email", "a@b.org"],
            ["pmc", "fetch", "--query", "x", "--email", "a@b.org"],
        ],
        ids=["europepmc", "pmc"],
    )
    def test_search_commands_need_a_cap(
        self, runner: CliRunner, requests_mock, args: list[str]
    ) -> None:
        result = runner.invoke(cli, [*args, "--out", "o", "--json"])

        assert error(result)["error"]["code"] == "cap_required"
        assert not requests_mock.request_history
        assert not Path("o").exists()

    def test_pmc_sync_download_needs_max_files(self, runner: CliRunner) -> None:
        Path("storage").mkdir()

        result = runner.invoke(
            cli, ["pmc", "sync", "--storage", "storage", "--download", "--json"]
        )

        document = error(result)
        assert document["error"]["code"] == "cap_required"
        assert "--max-files" in document["error"]["message"]

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_id_list_needs_no_cap(self, mock_fetch, runner: CliRunner) -> None:
        mock_fetch.return_value = {
            "articles_found": 1,
            "full_text_available": 1,
            "fetched": 1,
            "valid": 1,
            "incomplete": 0,
        }

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--pmcid", "PMC1", "--email", "a@b.org"]
            + ["--out", "o", "--json"],
        )

        assert result.exit_code == 0, result.output
        assert doc(result)["caps"]["max_results"] is None

    @patch("text_fetch.europepmc.fetch_europepmc")
    def test_people_need_no_cap(self, mock_fetch, runner: CliRunner) -> None:
        mock_fetch.return_value = {
            "articles_found": 0,
            "full_text_available": 0,
            "fetched": 0,
            "valid": 0,
            "incomplete": 0,
        }

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--query", "x", "--email", "a@b.org"]
            + ["--out", "o"],
        )

        assert result.exit_code == 0, result.output
        assert mock_fetch.call_args.kwargs["max_results"] is None


class TestDryRunJson:
    def test_unified_previews_each_source(
        self, runner: CliRunner, requests_mock
    ) -> None:
        requests_mock.get(_EPMC_SEARCH, json=_epmc_hits(12))
        _mock_pubmed(requests_mock, 250)
        path = _search_config(sources=["pmc", "europepmc"], max_results_per_source=100)

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", path, "--email", "a@b.org", "--out", "o"]
            + ["--dry-run", "--json", "--yes"],
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        assert document["dry_run"] is True
        pmc, epmc = document["sources"]["pmc"], document["sources"]["europepmc"]
        assert (pmc["matched"], pmc["selected"], pmc["truncated"]) == (250, 100, True)
        assert (epmc["matched"], epmc["selected"], epmc["truncated"]) == (12, 12, False)
        assert epmc["samples"][0]["title"] == "Ebola vaccines"
        assert document["totals"] == {
            "matched": 262,
            "selected": 112,
            "expanded": 0,
            "truncated": True,
            "failed_sources": [],
        }
        assert document["caps"]["max_results"] == {"pmc": 100, "europepmc": 100}
        _no_downloads(requests_mock)
        assert not Path("o").exists()

    def test_failed_source_fails_the_preview(
        self, runner: CliRunner, requests_mock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)
        requests_mock.get(_EPMC_SEARCH, status_code=503)
        _mock_pubmed(requests_mock)
        path = _search_config(sources=["pmc", "europepmc"])

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", path, "--email", "a@b.org", "--out", "o"]
            + ["--dry-run", "--json"],
        )

        document = doc(result)
        assert document["ok"] is False
        assert document["sources"]["pmc"]["matched"] == 250
        assert document["sources"]["europepmc"]["error"]["code"] == "network_error"
        assert document["totals"]["failed_sources"] == ["europepmc"]
        assert error(result)["error"]["code"] == "network_error"
        assert result.exit_code == 11

    def test_unified_expansion_saves_its_plan(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        apis = expansion_apis()
        path = _search_config(sources=["europepmc"])

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", path, "--expand-references", "--email"]
            + ["a@b.org", "--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        preview = doc(result)["sources"]["europepmc"]
        assert (preview["matched"], preview["samples"][0]["pmcid"]) == (1, "PMC1")
        expansion = preview["expansion"]
        assert expansion["seeds"]["downloadable"] == 1
        assert expansion["downloadable"] == 2
        assert expansion["papers_to_download"] == 3
        assert Path(expansion["plan"]).is_file()
        assert doc(result)["totals"]["expanded"] == 2
        assert apis.downloads == []

    @pytest.mark.parametrize(
        ("command", "max_expansion", "truncated", "left_out"),
        # The seed has four references
        [
            ("europepmc", "1", True, 3),
            ("europepmc", "4", False, 0),
            ("fetch", "1", True, 3),
        ],
        ids=["europepmc-cut", "europepmc-fits", "fetch-cut"],
    )
    def test_expansion_cap_is_reported(
        self,
        runner: CliRunner,
        expansion_apis,
        command: str,
        max_expansion: str,
        truncated: bool,
        left_out: int,
    ) -> None:
        apis = expansion_apis(n_references=2)
        if command == "europepmc":
            args = ["europepmc", "fetch", "--query", "x"]
        else:
            args = ["fetch", "--config-file", _search_config(sources=["europepmc"])]

        result = runner.invoke(
            cli,
            [*args, "--expand-references", "--max-expansion", max_expansion]
            + ["--email", "a@b.org", "--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        expansion = document["sources"]["europepmc"]["expansion"]
        assert expansion["max_expansion"] == int(max_expansion)
        assert expansion["unique_expanded"] == int(max_expansion)
        assert expansion["truncated"] is truncated
        assert expansion["truncated_by_max"] == left_out
        assert document["totals"]["truncated"] is truncated
        assert apis.downloads == []

    def test_europepmc_preview(self, runner: CliRunner, requests_mock) -> None:
        search = requests_mock.get(_EPMC_SEARCH, json=_epmc_hits(3419))

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--keyword", "ebola", "--email", "a@b.org"]
            + ["--max-papers", "50", "--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        preview = doc(result)["sources"]["europepmc"]
        assert (preview["matched"], preview["selected"]) == (3419, 50)
        assert "HAS_FT:Y" in search.last_request.qs["query"][0].upper()
        assert search.call_count == 1
        assert not Path("o").exists()

    def test_europepmc_expansion_preview_downloads_nothing(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        apis = expansion_apis()

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--query", "x", "--expand-references"]
            + ["--email", "a@b.org", "--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        expansion = doc(result)["sources"]["europepmc"]["expansion"]
        assert expansion["downloadable"] == 2
        assert apis.downloads == []

    def test_europepmc_dry_run_yes_fetches_the_plan_shown(
        self, runner: CliRunner, expansion_apis
    ) -> None:
        """People see the preview, then the same plan is fetched (no re-search)."""
        apis = expansion_apis()

        result = runner.invoke(
            cli,
            ["europepmc", "fetch", "--query", "x", "--expand-references"]
            + ["--email", "a@b.org", "--out", "o", "--dry-run", "--yes"],
        )

        assert result.exit_code == 0, result.output
        assert "EXPANSION DRY-RUN REPORT" in result.output
        assert result.output.index("DRY-RUN") < result.output.index("CORPUS SUMMARY")
        assert apis.seed_searches == 1
        assert sorted(apis.downloads) == ["PMC1", "PMC11", "PMC12"]

    def test_pmc_preview(self, runner: CliRunner, requests_mock) -> None:
        _mock_pubmed(requests_mock, 30)

        result = runner.invoke(
            cli,
            ["pmc", "fetch", "--query", "optics", "--email", "a@b.org"]
            + ["--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        preview = doc(result)["sources"]["pmc"]
        assert (preview["matched"], preview["selected"]) == (30, 30)
        assert preview["samples"][0]["pmcid"] == "PMC11"
        _no_downloads(requests_mock)

    @pytest.mark.parametrize("server", ["biorxiv", "medrxiv"])
    def test_preprint_preview(
        self, runner: CliRunner, requests_mock, server: str
    ) -> None:
        requests_mock.get(
            f"{_BIORXIV}/{server}/2024-01-01/2024-01-31/0", json=_listing(142)
        )

        result = runner.invoke(
            cli,
            [server, "fetch", "--start-date", "2024-01-01", "--end-date"]
            + ["2024-01-31", "--max-papers", "20", "--out", "o", "--dry-run"]
            + ["--json"],
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        preview = document["sources"][server]
        assert (preview["matched"], preview["selected"]) == (142, 20)
        assert preview["samples"][0]["doi"] == "10.1101/2024.01.15.1"
        assert document["caps"] == {"max_results": 20}
        assert not Path("o").exists()

    def test_arxiv_preview(self, runner: CliRunner, requests_mock) -> None:
        requests_mock.get(
            ArxivClient.BASE_URL,
            text='<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
            "<o:totalResults>7</o:totalResults></feed>",
        )

        result = runner.invoke(
            cli,
            ["arxiv", "fetch", "--categories", "q-bio.MN", "--out", "o"]
            + ["--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        assert doc(result)["sources"]["arxiv"]["matched"] == 7

    def test_chemrxiv_preview(self, runner: CliRunner, requests_mock) -> None:
        requests_mock.get(
            ChemrxivClient.BASE_URL + ChemrxivClient.WORKS,
            json={"message": {"items": [], "total-results": 321}},
        )

        result = runner.invoke(
            cli,
            ["chemrxiv", "fetch", "--term", "perovskite", "--out", "o"]
            + ["--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        preview = doc(result)["sources"]["chemrxiv"]
        assert (preview["matched"], preview["selected"]) == (321, 100)

    def test_osti_preview(self, runner: CliRunner, requests_mock) -> None:
        requests_mock.get(OstiClient.BASE_URL, json=[], headers={"X-Total-Count": "57"})

        result = runner.invoke(
            cli,
            ["osti", "fetch", "--query", "ebola", "--max-papers", "all"]
            + ["--out", "o", "--dry-run", "--json"],
        )

        assert result.exit_code == 0, result.output
        preview = doc(result)["sources"]["osti"]
        assert (preview["matched"], preview["selected"]) == (57, 57)
        assert preview["max_results"] is None

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_json_dry_run_never_fetches(
        self, mock_fetch, runner: CliRunner, requests_mock
    ) -> None:
        """Even with --yes, a JSON dry run only previews."""
        requests_mock.get(
            f"{_BIORXIV}/biorxiv/2024-01-01/2024-01-31/0", json=_listing(1)
        )

        result = runner.invoke(
            cli,
            ["biorxiv", "fetch", "--start-date", "2024-01-01", "--end-date"]
            + ["2024-01-31", "--out", "o", "--dry-run", "--yes", "--json"],
        )

        assert result.exit_code == 0, result.output
        mock_fetch.assert_not_called()


def _biorxiv_stats(**extra: Any) -> dict[str, Any]:
    return {
        "source": "biorxiv",
        "articles_found": 3,
        "jats_direct": 2,
        "pdf_converted": 1,
        "valid": 2,
        "incomplete": 1,
        "errors": 0,
        "unique_dois": ["10.1101/a", "10.1101/b"],
        **extra,
    }


class TestYesAndConfirmation:
    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_dry_run_yes_fetches_after_the_preview(
        self, mock_fetch, runner: CliRunner, requests_mock
    ) -> None:
        mock_fetch.return_value = _biorxiv_stats()
        requests_mock.get(
            f"{_BIORXIV}/biorxiv/2024-01-01/2024-01-31/0", json=_listing(3)
        )

        result = runner.invoke(
            cli,
            ["biorxiv", "fetch", "--start-date", "2024-01-01", "--end-date"]
            + ["2024-01-31", "--out", "o", "--dry-run", "--yes"],
        )

        assert result.exit_code == 0, result.output
        assert "3 matched, 3 selected" in result.output
        assert "Continue with fetch?" not in result.output
        mock_fetch.assert_called_once()

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_dry_run_asks_people(
        self, mock_fetch, runner: CliRunner, requests_mock
    ) -> None:
        requests_mock.get(
            f"{_BIORXIV}/biorxiv/2024-01-01/2024-01-31/0", json=_listing(3)
        )

        result = runner.invoke(
            cli,
            ["biorxiv", "fetch", "--start-date", "2024-01-01", "--end-date"]
            + ["2024-01-31", "--out", "o", "--dry-run"],
            input="n\n",
        )

        assert result.exit_code == 0, result.output
        assert "Fetch cancelled." in result.output
        mock_fetch.assert_not_called()

    @pytest.mark.parametrize("flag", ["--yes", "-y", "--force"])
    def test_workspace_clear_yes(self, runner: CliRunner, flag: str) -> None:
        from text_fetch.workspace import Workspace

        ws = Workspace.init("ws")
        ws.record_search(config={"source": "biorxiv", "days": 3}, command="x", stats={})

        result = runner.invoke(cli, ["workspace", "clear", "ws", flag, "--json"])

        assert result.exit_code == 0, result.output
        assert doc(result)["cleared"] is True
        assert Workspace.load("ws").get_searches() == []

    def test_json_never_prompts(self, runner: CliRunner) -> None:
        from text_fetch.workspace import Workspace

        ws = Workspace.init("ws")
        ws.record_search(config={"source": "biorxiv", "days": 3}, command="x", stats={})

        result = runner.invoke(cli, ["workspace", "clear", "ws", "--json"])

        assert result.exit_code == 8
        document = error(result)
        assert document["error"]["code"] == "confirmation_required"
        assert "--yes" in document["error"]["message"]
        assert len(Workspace.load("ws").get_searches()) == 1

    def test_from_plan_needs_yes_in_json(self, runner: CliRunner) -> None:
        plan = Path("plan.json")
        plan.write_text(
            json.dumps(
                {
                    "created_at": "2025-01-25T12:00:00Z",
                    "text_fetch_version": "0.3.4",
                    "config_file": "test.json",
                    "query": "test",
                    "sources": ["europepmc"],
                    "seed_pmcids": ["PMC1"],
                    "expanded_pmcids": [],
                }
            )
        )

        result = runner.invoke(
            cli,
            ["fetch", "--from-plan", str(plan), "--email", "a@b.org", "--out", "o"]
            + ["--json"],
        )

        assert error(result)["error"]["code"] == "confirmation_required"
        assert not Path("o").exists()

    def test_pmc_sync_large_download_needs_yes(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        synced: list[int | None] = []

        class FakeClient:
            def __init__(self, storage: str, subsets: list[str] | None = None) -> None:
                pass

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *exc: object) -> None:
                pass

            def get_all_entries(self) -> list[object]:
                return [object()] * 1500

            def sync(self, update_only, progress_callback, max_files):
                synced.append(max_files)
                return {"downloaded": 2, "failed": 0, "bytes_downloaded": 10}

        monkeypatch.setattr("text_fetch.pmc_oa.PMCOAClient", FakeClient)
        Path("storage").mkdir()
        args = ["pmc", "sync", "--storage", "storage", "--download"]
        args += ["--max-files", "all", "--json"]

        refused = runner.invoke(cli, args)
        accepted = runner.invoke(cli, [*args, "--yes"])

        assert error(refused)["error"]["code"] == "confirmation_required"
        assert accepted.exit_code == 0, accepted.output
        document = doc(accepted)
        assert (document["to_download"], document["downloaded"]) == (1500, 2)
        assert synced == [0]


class TestFetchResults:
    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_one_source_result(self, mock_fetch, runner: CliRunner) -> None:
        def fetch(**kwargs: Any) -> dict[str, Any]:
            logging.getLogger("text_fetch.biorxiv").warning("A slow server")
            return _biorxiv_stats()

        mock_fetch.side_effect = fetch

        result = runner.invoke(
            cli,
            ["biorxiv", "fetch", "--days", "3", "--max-papers", "7"]
            + ["--out", "o", "--json"],
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        assert mock_fetch.call_args.kwargs["max_results"] == 7
        source = document["sources"]["biorxiv"]
        assert source["ok"] is True
        assert (source["selected"], source["fetched"], source["valid"]) == (3, 3, 2)
        assert (source["max_results"], source["truncated"]) == (7, False)
        assert "unique_dois" not in source["details"]
        assert document["output"] == {"dir": "o", "workspace": None}
        assert document["tarball"] is None
        assert document["warnings"] == ["A slow server"]

    @patch("text_fetch.biorxiv.fetch_biorxiv")
    def test_search_error_codes(self, mock_fetch, runner: CliRunner) -> None:
        mock_fetch.return_value = _biorxiv_stats(search_error="bioRxiv is down")
        args = ["biorxiv", "fetch", "--days", "3", "--out", "o"]

        coded = runner.invoke(cli, [*args, "--json"])
        human = runner.invoke(cli, args)

        assert error(coded)["error"]["code"] == "network_error"
        assert coded.exit_code == 11
        assert human.exit_code == 1
        assert "Error: bioRxiv is down" in human.output

    @pytest.mark.parametrize(
        ("status", "code", "exit_code"),
        [
            (429, "rate_limited", 9),
            (403, "auth_required", 10),
            (500, "network_error", 11),
        ],
    )
    @pytest.mark.parametrize("dry_run", [False, True], ids=["fetch", "dry-run"])
    def test_failed_search_codes_follow_the_cause(
        self,
        runner: CliRunner,
        requests_mock,
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        code: str,
        exit_code: int,
        dry_run: bool,
    ) -> None:
        """A fetch reports the same code as its preview for the same failure."""
        monkeypatch.setattr("time.sleep", lambda s: None)
        requests_mock.get(
            f"{_BIORXIV}/biorxiv/2024-01-01/2024-01-31/0", status_code=status
        )
        args = ["biorxiv", "fetch", "--start-date", "2024-01-01", "--end-date"]
        args += ["2024-01-31", "--out", "o", "--json"]

        result = runner.invoke(cli, [*args, "--dry-run"] if dry_run else args)

        assert result.exit_code == exit_code, result.output
        assert error(result)["error"]["code"] == code

    @pytest.mark.parametrize("dry_run", [False, True], ids=["fetch", "dry-run"])
    def test_europepmc_rate_limit_code(
        self, runner: CliRunner, requests_mock, dry_run: bool
    ) -> None:
        requests_mock.get(_EPMC_SEARCH, status_code=429)
        args = ["europepmc", "fetch", "--query", "x", "--max-results", "5"]
        args += ["--email", "a@b.org", "--out", "o", "--json"]

        result = runner.invoke(cli, [*args, "--dry-run"] if dry_run else args)

        assert result.exit_code == 9, result.output
        assert error(result)["error"]["code"] == "rate_limited"

    @pytest.mark.parametrize("dry_run", [False, True], ids=["fetch", "dry-run"])
    def test_pubmed_rate_limit_code(
        self,
        runner: CliRunner,
        requests_mock,
        monkeypatch: pytest.MonkeyPatch,
        dry_run: bool,
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)
        requests_mock.get(f"{NCBIClient.BASE_URL}/esearch.fcgi", status_code=429)
        args = ["pmc", "fetch", "--query", "x", "--max-results", "5"]
        args += ["--email", "a@b.org", "--out", "o", "--json"]

        result = runner.invoke(cli, [*args, "--dry-run"] if dry_run else args)

        assert result.exit_code == 9, result.output
        assert error(result)["error"]["code"] == "rate_limited"

    @patch("text_fetch.fetch.unified_fetch")
    def test_unified_partial_failure_keeps_the_result(
        self, mock_fetch, runner: CliRunner
    ) -> None:
        mock_fetch.return_value = {
            "per_source": {
                "biorxiv": {"articles_found": 2, "valid": 2, "fetched": 2},
                "arxiv": {"search_error": "arXiv is down", "errors": 1},
            },
            "total_fetched": 2,
            "total_valid": 2,
            "total_incomplete": 0,
            "total_errors": 1,
            "duplicates_removed": 0,
        }
        path = _search_config(sources=["biorxiv", "arxiv"])

        result = runner.invoke(
            cli,
            ["fetch", "--config-file", path, "--max-results", "10", "--out", "o"]
            + ["--json"],
        )

        assert result.exit_code == 1
        document = doc(result)
        assert document["ok"] is False
        assert document["error"]["code"] == "error"
        assert document["sources"]["arxiv"]["error"] == "arXiv is down"
        assert document["sources"]["biorxiv"]["valid"] == 2
        assert error(result)["error"]["message"] == "Sources failed: arxiv"

    def test_workspace_update_dry_run_lists_searches(self, runner: CliRunner) -> None:
        from text_fetch.workspace import Workspace

        ws = Workspace.init("ws")
        ws.record_search(
            config={"source": "biorxiv", "days": 3}, command="cmd", stats={"valid": 1}
        )

        result = runner.invoke(
            cli, ["workspace", "update", "ws", "--dry-run", "--json"]
        )

        assert result.exit_code == 0, result.output
        document = doc(result)
        assert document["dry_run"] is True
        searches = document["sources"]["biorxiv"]["searches"]
        assert [s["source"] for s in searches] == ["biorxiv"]
        assert searches[0]["statistics"] == {"valid": 1}

    def test_workspace_list_and_build(self, runner: CliRunner) -> None:
        from text_fetch.workspace import Workspace

        ws = Workspace.init("ws")
        ws.record_search(config={"source": "biorxiv"}, command="cmd", stats={})

        listed = runner.invoke(cli, ["workspace", "list-searches", "ws", "--json"])
        built = runner.invoke(
            cli, ["workspace", "build", "ws", "--include-incomplete", "--json"]
        )

        assert [s["command"] for s in doc(listed)["searches"]] == ["cmd"]
        assert built.exit_code == 0, built.output
        document = doc(built)
        assert Path(document["tarball"]).is_file()
        assert document["files_included"] == 0
        assert document["size_bytes"] > 0
