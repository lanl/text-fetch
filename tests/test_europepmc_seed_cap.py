"""Explicit Europe PMC seed budgets across preview, expansion and download."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from click.testing import CliRunner

from text_fetch.cli import cli
from text_fetch.europepmc import EuropePMCClient


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("preview", [False, True])
def test_cap_after_normalization(tmp_path, expansion_apis, expand, preview):
    apis = expansion_apis()
    args = [
        "europepmc",
        "fetch",
        "--pmcid",
        "1",
        "--pmcid",
        "pmc1",
        "--pmcid",
        "PMC2",
        "--max-papers",
        "1",
        "--email",
        "a@example.org",
        "--out",
        str(tmp_path),
        "--json",
    ]
    if expand:
        args += ["--expand-references", "--max-expansion", "all"]
    if preview:
        args.append("--dry-run")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    source = document["sources"]["europepmc"]
    assert document["caps"]["max_results"] == source["max_results"] == 1
    assert (source["matched"], source["selected"], source["truncated"]) == (2, 1, True)
    if preview:
        assert [row["pmcid"] for row in source["samples"]] == ["PMC1"]
        assert apis.downloads == []
        if not expand:
            assert apis.mock.request_history == []
    else:
        assert (
            source["details"]["articles_found"]
            == source["details"]["full_text_available"]
            == 1
        )
        assert apis.downloads == (["PMC1", "PMC11", "PMC12"] if expand else ["PMC1"])
    assert all(
        "pmc2" not in request.url.lower() for request in apis.mock.request_history
    )


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize(
    ("filters", "matched", "selected_id"),
    [
        (["--exclude-type", "Review", "--prefer-type", "Editorial"], 2, "PMC3"),
        (["--include-type", "Editorial"], 1, "PMC3"),
        (["--include-type", "Case Reports"], 0, None),
    ],
)
def test_type_selection_precedes_explicit_seed_cap(
    tmp_path, expansion_apis, expand, preview, filters, matched, selected_id
):
    api = expansion_apis()
    api.references = []
    labels = {"PMC1": "Review", "PMC2": "Journal Article", "PMC3": "Editorial"}

    def metadata(request, context):
        query = parse_qs(urlsplit(request.url).query)["query"][0]
        ids = query.removeprefix("PMCID:(").removesuffix(")").split(" OR ")
        hits = [
            {
                "source": "PMC",
                "id": pmcid,
                "pmcid": pmcid,
                "pubTypeList": {"pubType": [labels[pmcid]]},
            }
            for pmcid in reversed(ids)
        ]
        return {"hitCount": len(hits), "resultList": {"result": hits}}

    api.mock.get(f"{EuropePMCClient.BASE_URL}/search", json=metadata)
    args = [
        "europepmc",
        "fetch",
        "--pmcid",
        "1",
        "--pmcid",
        "pmc1",
        "--pmcid",
        "2",
        "--pmcid",
        "3",
        "--max-papers",
        "1",
        "--email",
        "a@example.org",
        "--out",
        str(tmp_path),
        "--json",
        *filters,
    ]
    if expand:
        args += ["--expand-references", "--max-expansion", "1"]
    if preview:
        args.append("--dry-run")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    source = json.loads(result.stdout)["sources"]["europepmc"]
    selected = [selected_id] if selected_id else []
    assert (source["matched"], source["selected"], source["truncated"]) == (
        matched,
        len(selected),
        matched > len(selected),
    )
    if preview:
        assert [row["pmcid"] for row in source["samples"]] == selected
    assert api.downloads == ([] if preview else selected)
    walked = [
        urlsplit(req.url).path.split("/")[-2].upper()
        for req in api.mock.request_history
        if "/references" in req.url
    ]
    assert walked == (selected if expand else [])
