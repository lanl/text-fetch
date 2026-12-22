"""Offline PDF batch processing through the CLI."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from text_fetch.cli import cli
from text_fetch.cli._agent import OFFLINE_ENV_VARS


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in OFFLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return CliRunner()


@pytest.mark.parametrize("setting", ["--offline", *OFFLINE_ENV_VARS])
def test_pdf_batch_blocks_ncbi_before_work(runner, monkeypatch, requests_mock, setting):
    args = [
        "pdf",
        "batch",
        "--dir",
        ".",
        "--out",
        "out",
        "--workspace",
        "ws",
        "--resolve-ncbi",
        "--json",
    ]
    if setting == "--offline":
        args.append(setting)
    else:
        monkeypatch.setenv(setting, "1")
    result = runner.invoke(cli, args)
    assert result.exit_code == 6
    assert (
        json.loads(result.stderr.strip().splitlines()[-1])["error"]["code"]
        == "offline_mode"
    )
    assert not requests_mock.request_history
    assert not Path("ws").exists()
    assert not Path("out").exists()


def test_pdf_batch_without_ncbi_allows_local_work_offline(runner):
    result = runner.invoke(
        cli, ["pdf", "batch", "--dir", ".", "--out", "out", "--offline", "--json"]
    )
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["total"] == document["duplicates_skipped"] == 0
    assert document["tarball"] is None


def test_failed_batch_reports_errors(runner, monkeypatch):
    Path("paper.pdf").touch()
    monkeypatch.setattr(
        "text_fetch.pdf.process_pdf_batch",
        lambda **kwargs: {
            "total": 1,
            "valid": 0,
            "incomplete": 0,
            "errors": 1,
            "results": [],
        },
    )
    result = runner.invoke(
        cli, ["pdf", "batch", "--dir", ".", "--out", "out", "--json"]
    )
    assert result.exit_code == 1
    document = json.loads(result.stdout)
    assert document["ok"] is False
    assert document["errors"] == 1
    assert document["error"]["code"] == "error"
