"""Publication and submission dates through preview, expansion and replay."""

import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from text_fetch.biorxiv import BiorxivClient
from text_fetch.cli import cli
from text_fetch.europepmc import EuropePMCClient, expand_papers
from text_fetch.ncbi import NCBIClient
from text_fetch.query import DateRange, SearchConfig, SearchConfigError


def invoke(*args):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_arxiv_uses_inclusive_utc_submission_dates():
    config = SearchConfig.from_dict(
        {
            "author": "Wang",
            "date_range": {"start": "2024/02/29", "end": "2024/03/01"},
            "expansion_date_range": {"end": "2020/12/31"},
        }
    )
    assert (
        config.to_arxiv_query()
        == '(au:"Wang") AND submittedDate:[202402290000 TO 202403012359]'
    )
    assert SearchConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


@pytest.mark.parametrize("key", ["date_range", "expansion_date_range"])
@pytest.mark.parametrize(
    "bounds",
    [
        {"start": "2024/02/30"},
        {"start": "2024/01/02", "end": "2024/01/01"},
        {"end": 100},
        {},
    ],
)
def test_invalid_date_config(key, bounds):
    with pytest.raises(SearchConfigError, match=key):
        SearchConfig.from_dict({key: bounds})


def test_pmc_cli_dates_on_compound_query_and_replay(
    requests_mock, no_rate_limit, tmp_path
):
    requests_mock.get(
        NCBIClient.BASE_URL + "/esearch.fcgi",
        json={"esearchresult": {"idlist": [], "count": "0"}},
    )
    corpus = tmp_path / "corpus"
    args = [
        "pmc",
        "fetch",
        "--query",
        "x OR y",
        "--date-to",
        "2020-05-16",
        "--email",
        "a@example.org",
        "--out",
        tmp_path,
        "--workspace",
        corpus,
        "--max-results",
        "1",
    ]
    preview = invoke(*args, "--dry-run")["sources"]["pmc"]
    assert preview["query"] == "(x OR y) AND 1000/01/01:2020/05/16[dp]"
    invoke(*args)
    invoke("workspace", "update", corpus, "--email", "a@example.org")
    assert all(
        r.qs["term"] == [preview["query"].lower()]
        for r in requests_mock.request_history
    )


@pytest.mark.parametrize("source", ["biorxiv", "medrxiv"])
def test_preprint_date_aliases_and_one_sided_end(
    source, requests_mock, no_rate_limit, tmp_path
):
    url = f"{BiorxivClient.BASE_URL}/details/{source}/2000-01-01/2024-01-21/0"
    requests_mock.get(
        url, json={"collection": [], "messages": [{"status": "no posts found"}]}
    )
    args = [source, "fetch", "--date-to", "2024-01-21", "--out", tmp_path]
    assert (
        invoke(*args, "--dry-run")["sources"][source]["query"]["end_date"]
        == "2024-01-21"
    )
    invoke(*args)
    assert [r.url for r in requests_mock.request_history] == [url, url]


def test_direct_and_unified_expansion_exclude_dates_before_the_budget(
    tmp_path, expansion_apis
):
    api = expansion_apis()
    api.references = [
        {"id": "90", "source": "MED", "pubYear": 1990},
        {"id": "91", "source": "MED"},
        {"id": "11", "source": "MED", "pubYear": "2021"},
        {"id": "12", "source": "MED", "pubYear": "2022"},
    ]
    corpus = tmp_path / "corpus"
    args = [
        "europepmc",
        "fetch",
        "--author",
        "Wang",
        "--expand-references",
        "--max-expansion",
        "1",
        "--max-results",
        "5",
        "--out",
        tmp_path,
        "--workspace",
        corpus,
        "--email",
        "a@example.com",
    ]
    bounds = [
        "--expansion-date-from",
        "2020-01-01",
        "--expansion-date-to",
        "2022-12-31",
    ]
    result = invoke(*args, *bounds, "--dry-run")["sources"]["europepmc"]["expansion"]
    assert (
        result["excluded_by_date"],
        result["unknown_publication_date"],
        result["truncated_by_max"],
    ) == (2, 1, 1)
    plan_path = corpus / ".expansion_plan.json"
    assert json.loads(plan_path.read_text())["expanded_pmcids"] == ["PMC11"]
    # Changing just the expansion dates invalidates the saved preview.
    config = tmp_path / "dates.json"
    config.write_text(
        json.dumps(
            {
                "author": "Wang",
                "sources": ["europepmc"],
                "expand_references": True,
                "max_expansion": 1,
                "date_range": {"start": "2024/01/01", "end": "2024/12/31"},
                "expansion_date_range": {"start": "2022/01/01", "end": "2022/12/31"},
            }
        )
    )
    result = invoke(
        "fetch",
        "--config-file",
        config,
        "--workspace",
        corpus,
        "--out",
        tmp_path,
        "--email",
        "a@example.com",
        "--resume",
        "--dry-run",
    )["sources"]["europepmc"]
    assert result["expansion"]["excluded_by_date"] == 3
    plan = json.loads(plan_path.read_text())
    assert plan["expanded_pmcids"] == ["PMC12"]
    assert "FIRST_PDATE:[2024-01-01 TO 2024-12-31]" in plan["query"]
    assert api.downloads == []
    invoke(*args, *bounds)
    assert api.downloads == ["PMC1", "PMC11"]
    invoke("workspace", "update", corpus, "--email", "a@example.com")
    assert json.loads(plan_path.read_text())["expansion_config"][
        "expansion_date_range"
    ] == {"start": "2020/01/01", "end": "2022/12/31"}


def test_boundary_years_resolved_before_walking_next_hop():
    parser = EuropePMCClient()
    seed = parser._parse_article(
        {"id": "1", "source": "MED", "pmid": "1", "pmcid": "PMC1"}
    )
    client = Mock(spec=EuropePMCClient)
    links = {
        "1": [
            {"id": "2", "source": "MED", "pubYear": 2022},
            {"id": "3", "source": "MED", "pubYear": 2022},
        ],
        "3": [{"id": "4", "source": "MED", "firstPublicationDate": "2022-06-30"}],
    }
    client.get_all_references.side_effect = lambda _, id: links[id]
    client._lookup_ids.return_value = (
        {
            str(n): parser._parse_article(
                {"id": str(n), "source": "MED", "firstPublicationDate": day}
            )
            for n, day in [(2, "2022-07-01"), (3, "2022-06-01")]
        },
        [],
    )
    result = expand_papers(
        client,
        [seed],
        expand_references=True,
        depth=2,
        expansion_date_range=DateRange("2022/06/01", "2022/06/30"),
    )
    assert [p["id"] for p in result.all_papers] == ["3", "4"]
    assert result.expansion_stats["excluded_by_date"] == 1
    assert result.expansion_stats["unknown_publication_date"] == 0
    assert [call.args[1] for call in client.get_all_references.call_args_list] == [
        "1",
        "3",
    ]
    client._lookup_ids.assert_called_once_with(["2", "3"], "PMID")


def test_candidate_discovery_applies_expansion_dates(
    tmp_path, requests_mock, no_rate_limit
):
    cfg = tmp_path / "search.json"
    cfg.write_text(
        json.dumps(
            {"sources": ["europepmc"], "author": "Wang", "expand_references": True}
        )
    )
    lookup = EuropePMCClient.BASE_URL.rstrip("/") + "/search"

    def hit(number):
        return {
            "id": str(number),
            "source": "MED",
            "pmid": str(number),
            "pmcid": f"PMC{number}",
            "title": f"Measurements {number}",
        }

    requests_mock.get(
        lookup,
        [{"json": {"hitCount": 1, "resultList": {"result": [hit(n)]}}} for n in (1, 3)],
    )
    requests_mock.get(
        EuropePMCClient.BASE_URL.rstrip("/") + "/MED/1/references",
        json={
            "hitCount": 2,
            "referenceList": {
                "reference": [
                    {"id": "2", "source": "MED", "pubYear": 2010},
                    {"id": "3", "source": "MED", "pubYear": 2020},
                ]
            },
        },
    )
    output = tmp_path / "candidates.jsonl"
    result = invoke(
        "fetch",
        "--config-file",
        cfg,
        "--candidates",
        output,
        "--expansion-date-from",
        "2019-01-01",
        "--dry-run",
        "--out",
        tmp_path,
        "--candidate-limit",
        "10",
    )
    assert result["expansion"]["excluded_by_date"] == 1
    assert [json.loads(line)["id"] for line in output.read_text().splitlines()] == [
        "PMC1",
        "PMC3",
    ]
