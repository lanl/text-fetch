"""Tests for the OSTI.GOV source."""

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from click.testing import CliRunner

from text_fetch.cli import cli
from text_fetch.grobid import GROBIDClient
from text_fetch.osti import OstiClient, fetch_osti
from text_fetch.query import ALL_SOURCES, SearchConfig, SourceOptions
from text_fetch.workspace import Workspace

API = OstiClient.BASE_URL
PURL = "https://www.osti.gov/servlets/purl/"


def raw(osti_id: str = "3019978", doi: str | None = None, **extra) -> dict:
    """An OSTI.GOV JSON record as the live API returns it."""
    record = {
        "osti_id": osti_id,
        "title": f"Report {osti_id}",
        "authors": [
            "Stromberg, Zachary R. [Pacific Northwest National Laboratory (PNNL), "
            "Richland, WA (United States)]",
            "Silva, Elvia [Sandia National Laboratories (SNL-CA)] "
            "(ORCID:0000000227331999)",
        ],
        "description": "An abstract.",
        "product_type": "Technical Report",
        "doi": doi if doi is not None else f"10.2172/{osti_id}",
        "publication_date": "2026-01-05T00:00:00Z",
        "entry_date": "2026-08-24T07:40:32Z",
        "report_number": "LA-UR-26-12345",
        "research_orgs": ["Los Alamos National Laboratory (LANL)"],
        "links": [
            {"rel": "citation", "href": f"https://www.osti.gov/biblio/{osti_id}"},
            {"rel": "fulltext", "href": PURL + osti_id},
        ],
    }
    record.update(extra)
    if record["doi"] == "":
        del record["doi"]
    return record


class _Osti:
    """Mocked OSTI.GOV search, record lookup and full-text endpoints.

    The search pages through ``records``. Each full-text link serves a PDF
    naming its record, except the IDs in ``fail``.
    """

    def __init__(self, requests_mock, records: list[dict] | None = None) -> None:
        self.records = records if records is not None else [raw()]
        self.fail: set[str] = set()
        self.searches: list[dict[str, str]] = []
        self.downloads: list[str] = []

        def search(request, context):
            # requests_mock lowercases request.qs values; keep the dates' case
            params = {k: v[0] for k, v in parse_qs(urlsplit(request.url).query).items()}
            self.searches.append(params)
            page, rows = int(params["page"]), int(params["rows"])
            context.headers["X-Total-Count"] = str(len(self.records))
            return self.records[(page - 1) * rows : page * rows]

        def record(request, context):
            osti_id = request.path.rsplit("/", 1)[-1]
            found = [r for r in self.records if r["osti_id"] == osti_id]
            if not found:
                context.status_code = 404
                return {"errorDescription": "not found"}
            return found

        def pdf(request, context):
            osti_id = request.path.rsplit("/", 1)[-1]
            if osti_id in self.fail:
                context.status_code = 503
                return b""
            self.downloads.append(osti_id)
            return f"%PDF-1.7 osti {osti_id}".encode()

        requests_mock.get(API, json=search)
        requests_mock.get(re.compile(re.escape(API) + r"/[0-9]+$"), json=record)
        requests_mock.get(re.compile(re.escape(PURL) + r"[0-9]+$"), content=pdf)


@pytest.fixture
def grobid(monkeypatch):
    """GROBID stand-in: the JATS title names the PDF it was made from."""
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)

    def convert(self, data, stylesheet):
        name = data.decode().removeprefix("%PDF-1.7 ")
        return (
            "<article><front><article-meta><title-group><article-title>"
            f"{name}</article-title></title-group></article-meta></front></article>"
        )

    monkeypatch.setattr(GROBIDClient, "pdf_to_jats", convert)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch, no_rate_limit):
    """Keep the user's text-fetch.toml out of the CLI tests."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class TestParseRecord:
    def test_reads_metadata(self):
        record = OstiClient.parse_record(raw(doi="10.3389/FIMMU.2025.1682418"))
        assert record.osti_id == "3019978"
        assert record.authors == ["Stromberg, Zachary R.", "Silva, Elvia"]
        assert record.doi == "10.3389/fimmu.2025.1682418"
        assert record.publication_date == "2026-01-05"
        assert record.entry_date == "2026-08-24"
        assert record.product_type == "Technical Report"
        assert record.report_number == "LA-UR-26-12345"
        assert record.fulltext_url == PURL + "3019978"
        assert record.abstract == "An abstract."

    def test_patent_without_doi_or_full_text(self):
        record = OstiClient.parse_record(
            raw(
                doi="",
                product_type="Patent",
                links=[{"rel": "citation", "href": "https://www.osti.gov/biblio/1"}],
            )
        )
        assert record.doi is None
        assert record.fulltext_url is None

    @pytest.mark.parametrize("value", [[], {"osti_id": "abc"}, {"title": "x"}])
    def test_rejects_malformed_records(self, value):
        with pytest.raises(requests.RequestException):
            OstiClient.parse_record(value)


class TestSearchParams:
    def test_full_text_dates_and_types(self):
        params = OstiClient.search_params(
            query='"x-ray microscopy"',
            author="Hlavacek, William",
            product_types=["Technical Report", "Patent"],
            date_from="2024-01-31",
            date_to="2024-12-01",
            entry_from="2026-11-24",
        )
        assert params == {
            "has_fulltext": "true",
            "q": '"x-ray microscopy"',
            "author": "Hlavacek, William",
            "product_type": "Technical Report,Patent",
            "publication_date_start": "01/31/2024",
            "publication_date_end": "12/01/2024",
            "entry_date_start": "11/24/2026",
        }

    @pytest.mark.parametrize("value", ["2024/01/01", "01/31/2024", "2024-13-01"])
    def test_rejects_other_date_forms(self, value):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            OstiClient.search_params(date_from=value)

    @pytest.mark.parametrize(
        "name", ["Hlavacek, William", "Hlavacek, W. S.", "hlavacek"]
    )
    def test_accepts_last_first_or_surname(self, name):
        assert OstiClient.search_params(author=name)["author"] == name

    @pytest.mark.parametrize("name", ["hlavacek ws", "William Hlavacek"])
    def test_rejects_names_osti_would_mismatch(self, name):
        """OSTI finds nothing for "hlavacek ws" and others' papers for initials."""
        with pytest.raises(ValueError, match='"Last, First"'):
            OstiClient.search_params(author=name)


class TestIterSearch:
    @pytest.mark.parametrize(
        ("limit", "expected", "rows"), [(None, 250, 100), (30, 30, 30), (120, 120, 100)]
    )
    def test_pages_until_every_record_is_read(
        self, requests_mock, limit, expected, rows
    ):
        api = _Osti(requests_mock, [raw(str(n)) for n in range(1, 251)])
        records = list(OstiClient().iter_search(query="q", max_results=limit))
        assert [r.osti_id for r in records] == [str(n) for n in range(1, expected + 1)]
        assert {s["rows"] for s in api.searches} == {str(rows)}
        assert all(s["has_fulltext"] == "true" for s in api.searches)

    def test_record_shifted_onto_the_next_page_is_yielded_once(self, requests_mock):
        first = [raw(str(n)) for n in range(1, 101)]
        second = [raw("100"), raw("101")]
        requests_mock.get(
            API,
            [
                {"json": first, "headers": {"X-Total-Count": "102"}},
                {"json": second, "headers": {"X-Total-Count": "102"}},
            ],
        )
        ids = [r.osti_id for r in OstiClient().iter_search(query="q")]
        assert ids == [str(n) for n in range(1, 102)]

    def test_search_that_ends_early_fails(self, requests_mock):
        requests_mock.get(
            API,
            [
                {
                    "json": [raw(str(n)) for n in range(100)],
                    "headers": {"X-Total-Count": "150"},
                },
                {"json": [], "headers": {"X-Total-Count": "150"}},
            ],
        )
        with pytest.raises(requests.RequestException, match="100 of 150"):
            list(OstiClient().iter_search(query="q"))

    def test_missing_result_count_fails(self, requests_mock):
        requests_mock.get(API, json=[raw()])
        with pytest.raises(requests.RequestException, match="result count"):
            list(OstiClient().iter_search(query="q"))

    def test_server_error_fails(self, requests_mock):
        requests_mock.get(API, status_code=500)
        with pytest.raises(requests.HTTPError):
            list(OstiClient().iter_search(query="q"))

    def test_asks_for_json(self, requests_mock):
        api = _Osti(requests_mock)
        list(OstiClient().iter_search(query="q"))
        assert api.searches
        assert requests_mock.last_request.headers["Accept"] == "application/json"


class TestRecordIds:
    @pytest.mark.parametrize(
        "value",
        [
            "3019978",
            " 3019978 ",
            "OSTI:3019978",
            "osti_id:3019978",
            "https://www.osti.gov/biblio/3019978",
            "https://www.osti.gov/biblio/3019978-an-mrna-vaccine",
            "https://osti.gov/servlets/purl/3019978/",
            "https://www.osti.gov/pages/biblio/3019978",
        ],
    )
    def test_normalize(self, value):
        assert OstiClient.normalize_id(value) == "3019978"

    @pytest.mark.parametrize(
        "value",
        ["https://doi.org/10.2172/3019978", "10.2172/3019978", "LA-UR-26-1", ""],
    )
    def test_rejects_other_identifiers(self, value):
        with pytest.raises(ValueError):
            OstiClient.normalize_id(value)

    def test_lookup(self, requests_mock):
        _Osti(requests_mock)
        record = OstiClient().get_by_id("https://www.osti.gov/biblio/3019978")
        assert record is not None
        assert record.osti_id == "3019978"

    def test_missing_record(self, requests_mock):
        _Osti(requests_mock)
        assert OstiClient().get_by_id("42") is None

    def test_lookup_checks_the_returned_record(self, requests_mock):
        requests_mock.get(f"{API}/42", json=[raw("43")])
        with pytest.raises(requests.RequestException, match="43 for 42"):
            OstiClient().get_by_id("42")


class TestDownload:
    def test_downloads_the_pdf(self, requests_mock):
        api = _Osti(requests_mock)
        record = OstiClient.parse_record(raw())
        assert OstiClient().download_pdf(record) == b"%PDF-1.7 osti 3019978"
        assert api.downloads == ["3019978"]
        assert requests_mock.last_request.headers["Accept"] == "application/pdf"

    @pytest.mark.parametrize(
        "response",
        [
            {"text": "<html>Request access</html>"},
            {"status_code": 404},
            {"exc": requests.ConnectionError("reset")},
        ],
    )
    def test_unavailable_full_text(self, requests_mock, response):
        requests_mock.get(PURL + "3019978", **response)
        assert OstiClient().download_pdf(OstiClient.parse_record(raw())) is None

    def test_oversized_pdf_is_skipped(self, requests_mock, monkeypatch):
        monkeypatch.setattr(OstiClient, "MAX_PDF_BYTES", 10)
        requests_mock.get(PURL + "3019978", content=b"%PDF-1.7 " + b"x" * 100)
        assert OstiClient().download_pdf(OstiClient.parse_record(raw())) is None

    def test_record_without_link(self, requests_mock):
        record = OstiClient.parse_record(raw(links=[]))
        assert OstiClient().download_pdf(record) is None
        assert not requests_mock.called


class TestFetchOsti:
    def test_saves_each_pdf_as_jats(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock, [raw("1"), raw("2", doi="")])
        stats = fetch_osti(query="ebola", output_dir=tmp_path / "out")
        assert stats["errors"] == 0
        assert stats["fetched"] == stats["valid"] == 2
        assert api.downloads == ["1", "2"]
        assert "osti 2" in (tmp_path / "out/valid/osti_2.xml").read_text()
        assert not (tmp_path / "out/pdfs").exists()

    def test_original_survives_failed_conversion(
        self, tmp_path, requests_mock, grobid, monkeypatch
    ):
        _Osti(requests_mock)
        monkeypatch.setattr(GROBIDClient, "pdf_to_jats", lambda *_: None)
        stats = fetch_osti(osti_ids=["3019978"], output_dir=tmp_path, keep_pdfs=True)
        assert stats["errors"] == 1 and stats["pdfs_kept"] == 1
        assert (
            tmp_path / "pdfs/osti/3019978.pdf"
        ).read_bytes() == b"%PDF-1.7 osti 3019978"

    def test_checkpoint_retries_a_missing_original(
        self, tmp_path, requests_mock, grobid
    ):
        api = _Osti(requests_mock, [raw("1"), raw("2")])
        ws = Workspace.init(tmp_path / "ws")
        opts = dict(query="metrology", workspace=ws, keep_pdfs=True, resume=True)
        api.fail = {"2"}
        assert fetch_osti(**opts)["errors"] == 1
        (ws.path / "pdfs/osti/1.pdf").unlink()
        api.fail = {"1"}
        assert fetch_osti(**opts)["errors"] == 1
        api.fail.clear()
        stats = fetch_osti(**opts)
        assert stats["resumed_from"] == 1 and stats["pdfs_kept"] == 1
        assert api.downloads == ["1", "2", "1"]
        other = ws.path / "pdfs/osti/notes.pdf"
        other.write_bytes(b"personal")
        ws.clear(keep_history=True)
        assert sorted(p.name for p in other.parent.iterdir()) == ["notes.pdf"]

    def test_backfills_workspace_original_once(
        self, tmp_path, requests_mock, grobid, monkeypatch
    ):
        api = _Osti(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        fetch_osti(query="x", workspace=ws)
        monkeypatch.setattr(GROBIDClient, "is_available", lambda _: False)
        for expected in (1, 0):
            stats = fetch_osti(query="x", workspace=ws, keep_pdfs=True)
            assert stats["pdfs_kept"] == expected
            assert stats["duplicates_skipped"] == 1 and stats["converted"] == 0
        assert api.downloads == ["3019978", "3019978"]
        assert (
            ws.path / "pdfs/osti/3019978.pdf"
        ).read_bytes() == b"%PDF-1.7 osti 3019978"

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"query": "x", "date_from": "2024/01/01"},
            {"date_to": "Jan 2024"},
            {"author": "hlavacek ws"},
        ],
    )
    def test_bad_search_fails_before_anything_is_written(
        self, tmp_path, requests_mock, options
    ):
        with pytest.raises(ValueError):
            fetch_osti(**options, output_dir=tmp_path / "out")
        assert not requests_mock.called
        assert not (tmp_path / "out").exists()

    def test_skips_a_doi_the_workspace_has(self, tmp_path, requests_mock, grobid):
        """A journal article fetched from PMC isn't downloaded again."""
        doi = "10.3389/fimmu.2025.1682418"
        api = _Osti(requests_mock, [raw("1", doi=doi.upper()), raw("2")])
        ws = Workspace.init(tmp_path / "ws")
        ws.add_file("<article/>", doi, "pmc", "s", True)
        stats = fetch_osti(query="x", workspace=ws, grobid_url="http://g")
        assert api.downloads == ["2"]
        assert stats["duplicates_skipped"] == 1
        assert stats["fetched"] == 1

    def test_record_without_doi_is_fetched_once(self, tmp_path, requests_mock, grobid):
        """A patent has no DOI; its OSTI ID keeps a replay from refetching it."""
        api = _Osti(requests_mock, [raw("7", doi="", product_type="Patent")])
        ws = Workspace.init(tmp_path / "ws")
        first = fetch_osti(product_types=["Patent"], workspace=ws)
        second = fetch_osti(product_types=["Patent"], workspace=ws)
        assert api.downloads == ["7"]
        assert first["fetched"] == 1
        assert second["duplicates_skipped"] == 1
        assert [p.name for p in ws.valid_dir.glob("*.xml")] == ["osti_7.xml"]

    def test_failed_download_is_an_error(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock, [raw("1"), raw("2")])
        api.fail = {"1"}
        stats = fetch_osti(query="x", output_dir=tmp_path)
        assert stats["errors"] == 1
        assert stats["fetched"] == 1

    def test_failed_search_is_reported(self, tmp_path, requests_mock):
        requests_mock.get(API, status_code=503)
        stats = fetch_osti(query="x", output_dir=tmp_path)
        assert "OSTI search failed" in stats["search_error"]

    def test_unknown_id_is_an_error(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock, [raw("1")])
        stats = fetch_osti(osti_ids=["1", "99"], output_dir=tmp_path)
        assert stats["errors"] == 1
        assert api.downloads == ["1"]
        assert api.searches == []


class TestUpdate:
    KEY: dict[str, str | list[str] | None] = {
        "query": "x",
        "author": None,
        "product_types": [],
        "date_from": "2020-01-01",
        "date_to": None,
    }

    def test_update_asks_for_records_added_since_the_last_run(
        self, tmp_path, requests_mock, grobid, set_update_date
    ):
        api = _Osti(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "osti", "2026-06-10", self.KEY)

        stats = fetch_osti(query="x", date_from="2020-01-01", workspace=ws, update=True)

        assert stats["fetched"] == 1
        assert api.searches[0]["entry_date_start"] == "06/03/2026"
        # The requested publication dates are unchanged
        assert api.searches[0]["publication_date_start"] == "01/01/2020"
        assert ws.get_last_fetch_date("osti") == datetime.now(UTC).date().isoformat()

    def test_searches_keep_their_own_dates(
        self, tmp_path, requests_mock, grobid, set_update_date
    ):
        api = _Osti(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "osti", "2026-06-10", self.KEY)
        fetch_osti(query="y", date_from="2020-01-01", workspace=ws, update=True)
        assert "entry_date_start" not in api.searches[0]

    @pytest.mark.parametrize("cause", ["error", "limit"])
    def test_incomplete_fetch_keeps_the_date(
        self, tmp_path, requests_mock, grobid, set_update_date, cause
    ):
        api = _Osti(requests_mock, [raw("1"), raw("2")])
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "osti", "2026-06-10", self.KEY)
        options = dict(query="x", date_from="2020-01-01", workspace=ws, update=True)
        if cause == "error":
            api.fail = {"2"}
        else:
            options["max_results"] = 1

        fetch_osti(**options)

        assert ws.get_last_fetch_date("osti") == "2026-06-10"

    def test_id_list_sets_no_date(self, tmp_path, requests_mock, grobid):
        _Osti(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        stats = fetch_osti(osti_ids=["3019978"], workspace=ws, update=True)
        assert stats["fetched"] == 1
        assert ws.get_source_record("osti") is None


class TestUnified:
    def test_is_a_source(self):
        assert "osti" in ALL_SOURCES

    def test_params(self):
        config = SearchConfig(
            author="Hlavacek, William",
            keywords=["ebola", "marburg"],
            keyword_groups=[["vaccine"]],
            source_options={
                "osti": SourceOptions(
                    categories=["Technical Report"],
                    extra_keywords=["glycoprotein"],
                    max_results=5,
                )
            },
        )
        config.date_range = SearchConfig.from_dict(
            {"date_range": {"start": "2020/01/01", "end": "2024/12/31"}}
        ).date_range
        assert config.to_osti_params() == {
            "max_results": 5,
            "query": '("ebola" OR "marburg") AND "vaccine" AND "glycoprotein"',
            "author": "Hlavacek, William",
            "product_types": ["Technical Report"],
            "date_from": "2020-01-01",
            "date_to": "2024-12-31",
        }
        # Europe PMC still searches the author
        assert config.to_europepmc_query().startswith('AUTH:"Hlavacek, William"')

    def test_osti_author_overrides_a_pubmed_style_author(self):
        config = SearchConfig.from_dict(
            {
                "author": "hlavacek ws",
                "source_options": {"osti": {"author": "Hlavacek, William"}},
            }
        )
        assert config.to_osti_params()["author"] == "Hlavacek, William"
        assert config.to_pubmed_query() == "hlavacek ws[au]"
        assert config.to_dict()["source_options"] == {
            "osti": {"author": "Hlavacek, William"}
        }

    @pytest.mark.parametrize("value", [3, "", ["Hlavacek, William"]])
    def test_osti_author_must_be_text(self, value):
        from text_fetch.query import SearchConfigError

        with pytest.raises(SearchConfigError, match="author"):
            SearchConfig.from_dict({"source_options": {"osti": {"author": value}}})

    def test_pubmed_style_author_fails_only_the_osti_source(
        self, tmp_path, requests_mock
    ):
        from text_fetch.fetch import unified_fetch

        config = SearchConfig(author="hlavacek ws", sources=["osti"])
        stats = unified_fetch(
            config=config, output_dir=tmp_path, grobid_url="http://grobid.test"
        )
        assert "source_options.osti.author" in stats["per_source"]["osti"]["error"]
        assert not requests_mock.called

    def test_unified_fetch(self, tmp_path, requests_mock, grobid):
        from text_fetch.fetch import unified_fetch

        api = _Osti(requests_mock, [raw("1"), raw("2")])
        config = SearchConfig(keywords=["ebola"], sources=["osti"])
        stats = unified_fetch(
            config=config, output_dir=tmp_path, grobid_url="http://grobid.test"
        )
        assert stats["per_source"]["osti"]["errors"] == 0
        assert stats["total_fetched"] == 2
        assert api.searches[0]["q"] == '"ebola"'
        assert (tmp_path / "osti/valid/osti_1.xml").is_file()

    def test_unified_retention_survives_config_roundtrip(
        self, tmp_path, requests_mock, grobid
    ):
        from text_fetch.fetch import unified_fetch

        _Osti(requests_mock)
        config = SearchConfig.from_dict(
            {
                "keywords": ["metrology"],
                "sources": ["osti"],
                "source_options": {"osti": {"keep_pdfs": True}},
            }
        )
        stats = unified_fetch(
            config=SearchConfig.from_dict(config.to_dict()),
            output_dir=tmp_path,
            grobid_url="http://grobid.test",
        )
        assert stats["per_source"]["osti"]["pdfs_kept"] == 1
        assert (
            tmp_path / "osti/pdfs/osti/3019978.pdf"
        ).read_bytes() == b"%PDF-1.7 osti 3019978"

    def test_unified_fetch_needs_grobid(self, tmp_path, requests_mock):
        from text_fetch.fetch import unified_fetch

        config = SearchConfig(keywords=["ebola"], sources=["osti"])
        stats = unified_fetch(config=config, output_dir=tmp_path, grobid_url=None)
        assert "GROBID" in stats["per_source"]["osti"]["error"]
        assert not requests_mock.called


class TestCli:
    @staticmethod
    def invoke(*args: str):
        return CliRunner().invoke(cli, list(args))

    def test_unified_grobid_failure_keeps_pdf_and_exits_nonzero(
        self, tmp_path, requests_mock, grobid, monkeypatch
    ):
        import json

        _Osti(requests_mock)
        monkeypatch.setattr(GROBIDClient, "is_available", lambda _: False)
        cfg = tmp_path / "search.json"
        cfg.write_text(
            json.dumps(
                {
                    "keywords": ["metrology"],
                    "sources": ["osti"],
                    "source_options": {"osti": {"keep_pdfs": True}},
                }
            )
        )
        out = tmp_path / "out"
        run = self.invoke(
            "fetch",
            "--config-file",
            str(cfg),
            "--out",
            str(out),
            "--grobid-url",
            "http://grobid.test",
            "--max-papers",
            "5",
            "--yes",
            "--json",
        )
        assert run.exit_code == 1, run.output
        report = json.loads(run.stdout)
        assert report["ok"] is False and report["sources"]["osti"]["ok"] is False
        assert (
            out / "osti/pdfs/osti/3019978.pdf"
        ).read_bytes() == b"%PDF-1.7 osti 3019978"

    def test_keep_pdfs(self, tmp_path, requests_mock, grobid):
        _Osti(requests_mock)
        result = self.invoke(
            "osti",
            "fetch",
            "--osti-id",
            "3019978",
            "--out",
            str(tmp_path),
            "--keep-pdfs",
            "--yes",
            "--json",
        )
        assert result.exit_code == 0, result.output
        assert (
            tmp_path / "pdfs/osti/3019978.pdf"
        ).read_bytes() == b"%PDF-1.7 osti 3019978"
        assert (tmp_path / "valid/osti_3019978.xml").is_file()

    def test_fetch(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock)
        result = self.invoke(
            "osti",
            "fetch",
            "--query",
            "ebola AND vaccine",
            "--product-type",
            "Journal Article",
            "--product-type",
            "Technical Report",
            "--out",
            str(tmp_path / "out"),
        )
        assert result.exit_code == 0, result.output
        assert "PDFs downloaded: 1" in result.output
        assert api.searches[0]["product_type"] == "Journal Article,Technical Report"
        assert (tmp_path / "out/valid/osti_3019978.xml").is_file()

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ([], "--osti-id"),
            (["--query", "x", "--osti-id", "1"], "can't be combined"),
            (["--query", "x", "--date-from", "2024/01/01"], "YYYY-MM-DD"),
            (["--osti-id", "10.2172/1"], "Unrecognized OSTI identifier"),
            (["--query", "x", "--update"], "requires --workspace"),
            (["--author", "hlavacek ws"], '"Last, First"'),
        ],
    )
    def test_usage_errors(self, tmp_path, requests_mock, options, message):
        result = self.invoke("osti", "fetch", *options, "--out", str(tmp_path))
        assert result.exit_code == 2
        assert message in result.output
        assert not requests_mock.called

    def test_failed_record_fails_the_command(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock)
        api.fail = {"3019978"}
        result = self.invoke("osti", "fetch", "--query", "x", "--out", str(tmp_path))
        assert result.exit_code == 1
        assert "1 OSTI record(s) failed" in result.output

    def test_workspace_update_repeats_the_search(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock, [raw("1")])
        ws_path = tmp_path / "ws"
        first = self.invoke(
            "osti",
            "fetch",
            "--author",
            "Hlavacek, William",
            "--workspace",
            str(ws_path),
            "--out",
            str(tmp_path / "out"),
        )
        assert first.exit_code == 0, first.output
        # An ID list isn't a search, so it isn't replayed
        by_id = self.invoke(
            "osti", "fetch", "--osti-id", "1", "--workspace", str(ws_path), "--out", "o"
        )
        assert by_id.exit_code == 0, by_id.output
        api.records.append(raw("2"))
        api.searches.clear()

        result = self.invoke("workspace", "update", str(ws_path), "--source", "osti")

        assert result.exit_code == 0, result.output
        since = (datetime.now(UTC).date() - timedelta(days=7)).strftime("%m/%d/%Y")
        assert [(s["author"], s["entry_date_start"]) for s in api.searches] == [
            ("Hlavacek, William", since)
        ]
        assert api.downloads == ["1", "2"]
        assert "osti: 1 new" in result.output

    def test_unified_record_is_replayed(self, tmp_path, requests_mock, grobid):
        api = _Osti(requests_mock, [raw("1")])
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"keywords": ["ebola"], "sources": ["osti"]}))
        ws_path = tmp_path / "ws"
        first = self.invoke(
            "fetch",
            "--config-file",
            str(config),
            "--workspace",
            str(ws_path),
            "--out",
            str(tmp_path / "out"),
        )
        assert first.exit_code == 0, first.output
        api.searches.clear()

        result = self.invoke("workspace", "update", str(ws_path))

        assert result.exit_code == 0, result.output
        assert api.searches[0]["q"] == '"ebola"'
        assert "entry_date_start" in api.searches[0]


def test_dedupe_prefers_native_jats_over_osti(tmp_path):
    """Without a workspace, a PMC copy of an OSTI article wins."""
    from text_fetch.fetch import deduplicate_by_doi

    article = (
        '<article><front><article-meta><article-id pub-id-type="doi">10.1/x'
        "</article-id></article-meta></front></article>"
    )
    for source in ("osti", "pmc"):
        path = tmp_path / source / "valid" / f"{source}.xml"
        path.parent.mkdir(parents=True)
        path.write_text(article)
    stats = deduplicate_by_doi(tmp_path)
    assert stats["removed"] == 1
    assert (tmp_path / "pmc/valid/pmc.xml").is_file()
    assert not (tmp_path / "osti/valid/osti.xml").exists()
    assert Path(tmp_path / "_duplicates/osti_valid_osti.xml").is_file()
