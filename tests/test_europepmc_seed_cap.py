"""Explicit Europe PMC seed budgets across preview, expansion and download."""

import json

import pytest
from click.testing import CliRunner
from text_fetch.cli import cli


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
