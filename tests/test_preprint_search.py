"""Unified bioRxiv and medRxiv discovery, from config to saved JATS."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from click.testing import CliRunner
from requests_mock import Mocker

from text_fetch.biorxiv import BiorxivClient
from text_fetch.cli import cli
from text_fetch.common import RateLimiter
from text_fetch.europepmc import EuropePMCClient
from text_fetch.fetch import unified_fetch
from text_fetch.query import SearchConfig, SearchConfigError
from text_fetch.workspace import Workspace

SEARCH_URL = f"{EuropePMCClient.BASE_URL}/search"


@pytest.fixture(autouse=True)
def skip_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)


def test_grouped_keywords_and_source_terms_trigger_discovery() -> None:
    config = SearchConfig.from_dict(
        {
            "virus_keywords": ["term A", "term B"],
            "vaccine_keywords": ["term C"],
            "source_options": {"medrxiv": {"extra_keywords": ['term "D"']}},
        }
    )
    common = '(TITLE_ABS:"term A" OR TITLE_ABS:"term B") AND TITLE_ABS:"term C"'
    assert config.to_biorxiv_params("biorxiv")["search_query"] == common
    assert config.to_biorxiv_params("medrxiv")["search_query"] == (
        common + r' AND TITLE_ABS:"term \"D\""'
    )


@pytest.mark.parametrize(
    "groups",
    [
        [["sleep", "circadian rhythm"], ["memory"]],
        {"topic": ["sleep", "circadian rhythm"], "outcome": ["memory"]},
    ],
)
def test_explicit_keyword_groups_trigger_discovery_and_round_trip(groups) -> None:
    config = SearchConfig.from_dict({"keyword_groups": groups})
    assert config.to_dict()["keyword_groups"] == groups
    restored = SearchConfig.from_dict(config.to_dict())
    assert restored.validate() == []
    assert restored.all_keywords == ["sleep", "circadian rhythm", "memory"]
    assert restored.to_biorxiv_params()["search_query"] == (
        '(TITLE_ABS:"sleep" OR TITLE_ABS:"circadian rhythm") AND TITLE_ABS:"memory"'
    )
    assert restored.to_pubmed_query_by_category() == (
        '("sleep"[tiab] OR "circadian rhythm"[tiab]) AND "memory"[tiab]'
    )


def test_malformed_keyword_groups_cannot_turn_into_a_listing() -> None:
    with pytest.raises(SearchConfigError, match="keyword_groups"):
        SearchConfig.from_dict({"keyword_groups": ["sleep", "memory"]})


@pytest.mark.parametrize(
    ("server", "subject"),
    [("biorxiv", "systems_biology"), ("medrxiv", "geriatric_medicine")],
)
def test_unified_keyword_search_saves_only_matching_preprints(
    server: str, subject: str, tmp_path: Path, requests_mock: Mocker
) -> None:
    config = tmp_path / "search.json"
    config.write_text(
        json.dumps(
            {
                "sources": [server],
                "author": "Taylor J",
                "keywords": ["sleep", "circadian rhythm"],
                "disease_keywords": ["insomnia"],
                "date_range": {"start": "2024/01/01", "end": "2024/01/31"},
                "source_options": {server: {"categories": [subject]}},
            }
        )
    )
    wrong, unknown, match = "10.1101/123456", "10.1101/345678", "10.1101/234567"
    first_page = [
        {"id": "PPR1", "doi": wrong},
        {"id": "PPR2", "doi": wrong},
        {"id": "PPR3"},
        {"id": "PPR6", "doi": unknown},
    ]
    second_page = [
        {"id": "PPR4", "doi": match},
        {"id": "PPR5", "doi": "10.1101/unused"},
    ]
    search = requests_mock.get(
        SEARCH_URL,
        [
            {
                "json": {
                    "hitCount": 6,
                    "resultList": {"result": first_page},
                    "nextCursorMark": "next",
                }
            },
            {"json": {"hitCount": 6, "resultList": {"result": second_page}}},
        ],
    )
    base = f"{BiorxivClient.BASE_URL}/details/{server}"
    for doi, category in [
        (wrong, "ecology"),
        (unknown, None),
        (match, subject.replace("_", " ").title()),
    ]:
        latest = {
            "doi": doi,
            "server": server,
            "version": "10",
            "category": category,
            "jatsxml": f"https://example.org/{doi}.xml",
        }
        requests_mock.get(
            f"{base}/{doi}/na",
            json={
                "messages": [{"status": "ok"}],
                "collection": [
                    dict(latest, version="1", jatsxml="https://example.org/v1.xml"),
                    latest,
                    dict(latest, version="2", jatsxml="https://example.org/v2.xml"),
                ],
            },
        )
    xml = "<article><article-title>Sleep and insomnia</article-title><body><p>Short passage.</p></body></article>"
    requests_mock.get(f"https://example.org/{match}.xml", text=xml)
    corpus = tmp_path / "corpus"
    result = CliRunner().invoke(
        cli,
        [
            "fetch",
            "--config-file",
            str(config),
            "--max-results",
            "1",
            "--workspace",
            str(corpus),
            "--out",
            str(corpus),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Total fetched: 1" in result.output
    assert (
        Workspace.load(corpus).get_last_fetch_date(server) is None
    )  # Discovery stopped at its cap.
    assert Workspace.load(corpus).has_doi(match)
    saved = list(corpus.glob("*/*.xml"))
    assert len(saved) == 1
    assert saved[0].read_text() == xml

    queries = [parse_qs(urlsplit(r.url).query) for r in search.request_history]
    assert [q["cursorMark"] for q in queries] == [["*"], ["next"]]
    expected = (
        f'SRC:PPR AND PUBLISHER:"{server}" AND (AUTH:"Taylor J" AND '
        '(TITLE_ABS:"sleep" OR TITLE_ABS:"circadian rhythm") AND TITLE_ABS:"insomnia") '
        "AND FIRST_PDATE:[2024-01-01 TO 2024-01-31]"
    )
    assert all(q["query"] == [expected] for q in queries)
    assert [
        r.url for r in requests_mock.request_history if not r.url.startswith(SEARCH_URL)
    ] == [
        f"{base}/{wrong}/na",
        f"{base}/{unknown}/na",
        f"{base}/{match}/na",
        f"https://example.org/{match}.xml",
    ]


@pytest.mark.parametrize("failing_request", ["second search page", "DOI lookup"])
def test_failed_discovery_exits_nonzero_and_preserves_workspace_date(
    tmp_path: Path, requests_mock: Mocker, failing_request: str
) -> None:
    server = "medrxiv"
    ws = Workspace.load_or_init(tmp_path / "corpus")
    config = tmp_path / "search.json"
    config.write_text(json.dumps({"sources": [server], "author": "Taylor J"}))
    if failing_request == "second search page":
        requests_mock.get(
            SEARCH_URL,
            [
                {
                    "json": {
                        "hitCount": 2,
                        "nextCursorMark": "next",
                        "resultList": {"result": [{"id": "PPR1"}]},
                    }
                },
                {"status_code": 500},
            ],
        )
    else:
        doi = "10.1101/234567"
        requests_mock.get(
            SEARCH_URL,
            json={
                "hitCount": 1,
                "resultList": {"result": [{"id": "PPR1", "doi": doi}]},
            },
        )
        requests_mock.get(
            f"{BiorxivClient.BASE_URL}/details/{server}/{doi}/na", status_code=500
        )

    result = CliRunner().invoke(
        cli,
        [
            "fetch",
            "--config-file",
            str(config),
            "--workspace",
            str(ws.path),
            "--out",
            str(ws.path),
            "--update",
        ],
    )
    assert result.exit_code == 1
    assert "medrxiv search failed" in result.output
    assert Workspace.load(ws.path).get_last_fetch_date(server) is None


@pytest.mark.parametrize(
    "collection",
    [
        None,
        [{}],
        [{"doi": "10.1101/unrelated", "version": "1"}],
        [{"doi": "10.1101/234567", "version": "1", "server": "medRxiv"}],
    ],
    ids=["null", "missing-doi", "different-doi", "different-server"],
)
def test_malformed_doi_response_does_not_advance_workspace(
    collection, tmp_path: Path, requests_mock: Mocker
) -> None:
    ws = Workspace.load_or_init(tmp_path)
    doi = "10.1101/234567"
    requests_mock.get(
        SEARCH_URL,
        json={
            "hitCount": 1,
            "resultList": {"result": [{"id": "PPR1", "doi": doi}]},
        },
    )
    requests_mock.get(
        f"{BiorxivClient.BASE_URL}/details/biorxiv/{doi}/na",
        json={
            "messages": [{"status": "ok"}],
            "collection": collection,
        },
    )
    stats = unified_fetch(
        SearchConfig(author="Taylor J", sources=["biorxiv"]), workspace=ws
    )
    assert "Invalid biorxiv metadata" in stats["per_source"]["biorxiv"]["search_error"]
    assert stats["total_errors"] == 1
    assert ws.get_last_fetch_date("biorxiv") is None
    assert requests_mock.call_count == 2


@pytest.mark.parametrize(
    "page",
    [
        {"hitCount": 1},
        {"hitCount": 2, "resultList": {"result": [{"id": "PPR1"}]}},
    ],
    ids=["no-result-list", "missing-next-page"],
)
def test_incomplete_search_page_is_an_error(
    page, requests_mock: Mocker, tmp_path: Path
) -> None:
    requests_mock.get(SEARCH_URL, json=page)
    ws = Workspace.load_or_init(tmp_path)
    stats = unified_fetch(
        SearchConfig(keywords=["sleep"], sources=["biorxiv"]), workspace=ws
    )
    assert "Europe PMC" in stats["per_source"]["biorxiv"]["search_error"]
    assert stats["total_errors"] == 1
    assert ws.get_last_fetch_date("biorxiv") is None


def test_empty_author_search_uses_workspace_update_date(
    tmp_path: Path, requests_mock: Mocker
) -> None:
    ws = Workspace.load_or_init(tmp_path)
    page = requests_mock.get(
        SEARCH_URL, json={"hitCount": 0, "resultList": {"result": []}}
    )
    config = SearchConfig(author="Taylor J", sources=["biorxiv"])
    from datetime import date, timedelta

    unified_fetch(config, workspace=ws)
    completed = ws.get_last_fetch_date("biorxiv")
    assert completed is not None
    last_fetch = date.fromisoformat(completed) - timedelta(days=7)
    stats = unified_fetch(config, workspace=ws, update=True)
    assert stats["total_errors"] == 0
    assert stats["per_source"]["biorxiv"]["articles_found"] == 0
    assert requests_mock.call_count == 2
    request = page.last_request
    assert request is not None
    query = parse_qs(urlsplit(request.url).query)["query"][0]
    assert f"FIRST_PDATE:[{last_fetch} TO *]" in query


@pytest.mark.parametrize(
    "message", [{"status": "ok", "total": "0"}, {"status": "no posts found"}]
)
def test_category_listing_goes_directly_to_server(
    tmp_path: Path, requests_mock: Mocker, message
) -> None:
    config = SearchConfig.from_dict(
        {
            "sources": ["medrxiv"],
            "date_range": {"start": "2024/01/01", "end": "2024/01/31"},
            "source_options": {"medrxiv": {"categories": ["geriatric_medicine"]}},
        }
    )
    url = f"{BiorxivClient.BASE_URL}/details/medrxiv/2024-01-01/2024-01-31/0?category=geriatric_medicine"
    requests_mock.get(url, json={"collection": [], "messages": [message]})
    stats = unified_fetch(config, output_dir=tmp_path)
    assert stats["total_errors"] == 0
    assert [r.url for r in requests_mock.request_history] == [url]
