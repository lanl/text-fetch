"""Tests for search previews (dry runs that download nothing) (#70)."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests

from text_fetch.arxiv import ArxivClient
from text_fetch.chemrxiv import ChemrxivClient
from text_fetch.ncbi import NCBIClient, NCBIRequestError
from text_fetch.osti import OstiClient
from text_fetch.preview import (
    preview_arxiv,
    preview_chemrxiv,
    preview_europepmc,
    preview_expansion_seeds,
    preview_id_list,
    preview_osti,
    preview_pmc,
    preview_preprints,
    preview_source,
)
from text_fetch.query import SearchConfig

_EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_KEYS = {
    "source",
    "query",
    "matched",
    "matched_is_estimate",
    "max_results",
    "selected",
    "truncated",
    "samples",
    "notes",
}
_SAMPLE_KEYS = {"id", "title", "doi", "pmcid", "pmid", "date"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_rate_limit) -> None:
    """Run in an empty directory, to check that nothing is written."""
    monkeypatch.chdir(tmp_path)


def _check_shape(preview: dict) -> None:
    assert set(preview) == _KEYS
    for paper in preview["samples"]:
        keys = _SAMPLE_KEYS
        if (
            preview["source"] in ("pmc", "europepmc", "osti")
            and preview["query"] is not None
        ):
            keys = keys | {"publication_types", "source_types", "retracted"}
        assert set(paper) == keys
    assert not list(Path.cwd().iterdir()), "a preview wrote files"


def _esummary(pmids: list[str]) -> dict:
    docs = {
        pmid: {
            "title": f"Paper {pmid}",
            "pubtype": [],
            "sortpubdate": "2024/01/02 00:00",
            "articleids": [
                {"idtype": "doi", "value": f"10.1/{pmid}"},
                {"idtype": "pmc", "value": f"PMC{pmid}"},
            ],
        }
        for pmid in pmids
    }
    return {"result": {"uids": pmids, **docs}}


class TestPreviewPmc:
    def test_counts_and_samples_without_fetching(self, requests_mock) -> None:
        search = requests_mock.get(
            f"{NCBIClient.BASE_URL}/esearch.fcgi",
            json={"esearchresult": {"count": "250", "idlist": ["11", "12"]}},
        )
        summary = requests_mock.get(
            f"{NCBIClient.BASE_URL}/esummary.fcgi", json=_esummary(["11", "12"])
        )

        preview = preview_pmc("optics", email="a@b.org", max_results=100)

        _check_shape(preview)
        assert preview["matched"] == 250
        assert preview["selected"] == 100
        assert preview["truncated"] is True
        assert preview["samples"][0] == {
            "id": "PMC11",
            "source_types": {"pmc": []},
            "publication_types": [],
            "retracted": False,
            "title": "Paper 11",
            "doi": "10.1/11",
            "pmcid": "PMC11",
            "pmid": "11",
            "date": "2024/01/02 00:00",
        }
        assert search.call_count == summary.call_count == 1
        # No efetch: nothing was downloaded
        assert all("efetch" not in r.url for r in requests_mock.request_history)

    def test_no_cap_selects_every_match(self, requests_mock) -> None:
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esearch.fcgi",
            json={"esearchresult": {"count": "3", "idlist": ["1", "2", "3"]}},
        )
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esummary.fcgi", json=_esummary(["1", "2", "3"])
        )

        preview = preview_pmc("optics", email="a@b.org", max_results=0)

        assert preview["max_results"] is None
        assert preview["selected"] == 3
        assert preview["truncated"] is False

    def test_bad_summary_is_an_error(self, requests_mock) -> None:
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esearch.fcgi",
            json={"esearchresult": {"count": "1", "idlist": ["1"]}},
        )
        requests_mock.get(f"{NCBIClient.BASE_URL}/esummary.fcgi", json={"error": "x"})

        with pytest.raises(NCBIRequestError, match="ESummary"):
            preview_pmc("optics", email="a@b.org")


class TestPreviewEuropepmc:
    def test_hit_count_and_core_samples(self, requests_mock) -> None:
        search = requests_mock.get(
            _EPMC,
            json={
                "hitCount": 3419,
                "resultList": {
                    "result": [
                        {
                            "id": "1",
                            "source": "MED",
                            "pmid": "1",
                            "pmcid": "PMC1",
                            "doi": "10.1/1",
                            "title": "Ebola vaccines",
                            "firstPublicationDate": "2024-05-06",
                        }
                    ]
                },
            },
        )

        preview = preview_europepmc("ebola", max_results=50)

        _check_shape(preview)
        assert (preview["matched"], preview["selected"]) == (3419, 50)
        assert preview["truncated"] is True
        assert preview["samples"][0]["pmcid"] == "PMC1"
        assert preview["samples"][0]["date"] == "2024-05-06"
        assert search.last_request.qs["resulttype"] == ["core"]
        assert search.call_count == 1

    def test_pmcid_list_is_previewed_without_a_request(self, requests_mock) -> None:
        preview = preview_europepmc(pmcids=["PMC1", "pmc1", "2", "bad"])

        _check_shape(preview)
        assert preview["matched"] == preview["selected"] == 2
        assert [p["pmcid"] for p in preview["samples"]] == ["PMC1", "PMC2"]
        assert not requests_mock.request_history

    def test_failed_search_raises(self, requests_mock) -> None:
        requests_mock.get(_EPMC, status_code=500)

        with pytest.raises(requests.RequestException):
            preview_europepmc("ebola")


class TestPreviewPreprints:
    def test_listing_total_from_the_server(self, requests_mock) -> None:
        listing = requests_mock.get(
            "https://api.biorxiv.org/details/biorxiv/2024-01-01/2024-01-31/0",
            json={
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
                "messages": [
                    {"status": "ok", "count": "1", "cursor": "0", "total": "142"}
                ],
            },
        )

        preview = preview_preprints(
            "biorxiv", start_date="2024-01-01", end_date="2024-01-31"
        )

        _check_shape(preview)
        assert (preview["matched"], preview["selected"]) == (142, 100)
        assert preview["matched_is_estimate"] is False
        assert preview["samples"][0]["doi"] == "10.1101/2024.01.15.1"
        assert listing.call_count == 1

    def test_empty_listing(self, requests_mock) -> None:
        requests_mock.get(
            "https://api.biorxiv.org/details/medrxiv/2024-01-01/2024-01-31/0",
            json={"messages": [{"status": "no posts found"}]},
        )

        preview = preview_preprints(
            "medrxiv", start_date="2024-01-01", end_date="2024-01-31"
        )

        assert (preview["matched"], preview["selected"]) == (0, 0)
        assert preview["truncated"] is False

    def test_invalid_listing_raises(self, requests_mock) -> None:
        requests_mock.get(
            "https://api.biorxiv.org/details/biorxiv/2024-01-01/2024-01-31/0",
            json={"messages": []},
        )

        with pytest.raises(requests.RequestException, match="Invalid biorxiv"):
            preview_preprints("biorxiv", start_date="2024-01-01", end_date="2024-01-31")

    def test_term_search_is_an_estimate(self, requests_mock) -> None:
        search = requests_mock.get(
            _EPMC, json={"hitCount": 40, "resultList": {"result": []}}
        )

        preview = preview_preprints(
            "biorxiv",
            start_date="2024-01-01",
            end_date="2024-01-31",
            search_query="crispr",
            max_results=10,
        )

        assert preview["matched_is_estimate"] is True
        assert (preview["matched"], preview["selected"]) == (40, 10)
        assert "Counted by Europe PMC" in preview["notes"][0]
        assert "crispr" in search.last_request.qs["query"][0]

    def test_doi_list(self, requests_mock) -> None:
        preview = preview_preprints("biorxiv", dois=["10.1101/2024.01.15.1"])

        assert preview["matched"] == 1
        assert preview["samples"][0]["doi"] == "10.1101/2024.01.15.1"
        assert not requests_mock.request_history


class TestPreviewArxiv:
    def _feed(self, total: int) -> str:
        return (
            '<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
            f"<o:totalResults>{total}</o:totalResults>"
            "<entry><id>https://arxiv.org/abs/2401.00001v1</id>"
            "<title>A\n  title</title>"
            "<published>2024-01-02T00:00:00Z</published></entry></feed>"
        )

    def test_total_and_samples(self, requests_mock) -> None:
        page = requests_mock.get(ArxivClient.BASE_URL, text=self._feed(6))

        preview = preview_arxiv("cat:q-bio.MN", max_results=100)

        _check_shape(preview)
        assert (preview["matched"], preview["selected"]) == (6, 6)
        assert preview["samples"][0]["title"] == "A title"
        assert page.call_count == 1

    def test_result_window_caps_selection(self, requests_mock) -> None:
        requests_mock.get(ArxivClient.BASE_URL, text=self._feed(25_000))

        preview = preview_arxiv("all:x", max_results=0)

        assert preview["matched"] == 25_000
        assert preview["selected"] == ArxivClient.RESULT_WINDOW
        assert preview["truncated"] is True
        assert "at most 10,000" in preview["notes"][0]


class TestPreviewChemrxiv:
    def test_crossref_total(self, requests_mock) -> None:
        doi = "10.26434/chemrxiv.15002900/v1"
        works = requests_mock.get(
            ChemrxivClient.BASE_URL + ChemrxivClient.WORKS,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": doi,
                            "posted": {"date-parts": [[2026, 5, 8]]},
                            "title": ["Diffraction"],
                            "author": [{"given": "A", "family": "B"}],
                            "link": [],
                        }
                    ],
                    "total-results": 321,
                    "next-cursor": None,
                }
            },
        )

        preview = preview_chemrxiv(term="perovskite", max_results=100)

        _check_shape(preview)
        assert (preview["matched"], preview["selected"]) == (321, 100)
        assert preview["samples"][0]["doi"] == doi
        assert works.call_count == 1


class TestPreviewOsti:
    def test_total_count_header(self, requests_mock) -> None:
        records = requests_mock.get(
            OstiClient.BASE_URL,
            json=[
                {
                    "osti_id": "3019978",
                    "title": "Report 3019978",
                    "doi": "10.2172/3019978",
                    "publication_date": "2026-01-05T00:00:00Z",
                    "links": [],
                }
            ],
            headers={"X-Total-Count": "57"},
        )

        preview = preview_osti(query="ebola", max_results=0)

        _check_shape(preview)
        assert (preview["matched"], preview["selected"]) == (57, 57)
        assert preview["samples"][0]["id"] == "3019978"
        assert records.call_count == 1

    def test_id_list(self, requests_mock) -> None:
        preview = preview_osti(osti_ids=["3019978", "3019978"])

        assert preview["matched"] == 1
        assert not requests_mock.request_history


class TestPreviewHelpers:
    def test_id_list_counts_unique_ids(self) -> None:
        preview = preview_id_list("pmc", ["1", "2", "1"], "pmid")

        assert preview["matched"] == preview["selected"] == 2
        assert preview["samples"][0]["pmid"] == "1"

    def test_expansion_seeds_from_a_plan(self) -> None:
        seeds = {
            "query": "ebola",
            "matched": 30,
            "samples": [{"id": "PMC1", "title": "T"}],
        }

        preview = preview_expansion_seeds(seeds, 10)

        assert preview is not None
        assert (preview["matched"], preview["selected"]) == (30, 10)

    def test_expansion_seeds_of_an_old_plan(self) -> None:
        """A plan saved before seed counts were kept has nothing to show."""
        assert preview_expansion_seeds({"query": "ebola"}, 10) is None

    def test_source_uses_the_config_limit(self, requests_mock) -> None:
        requests_mock.get(_EPMC, json={"hitCount": 9, "resultList": {"result": []}})
        config = SearchConfig(keywords=["ebola"], max_results_per_source=4)

        preview = preview_source("europepmc", config)

        assert (preview["matched"], preview["selected"]) == (9, 4)

    def test_pmc_source_needs_an_email(self) -> None:
        with pytest.raises(ValueError, match="email"):
            preview_source("pmc", SearchConfig(keywords=["x"]))

    def test_unknown_source(self) -> None:
        with pytest.raises(ValueError, match="Unknown source"):
            preview_source("nope", SearchConfig(keywords=["x"]))
