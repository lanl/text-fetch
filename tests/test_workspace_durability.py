"""Regression tests for interrupted workspace saves and recovery."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
from click.testing import CliRunner
from text_fetch.cli import cli
from text_fetch.workspace import DOIIndex, Workspace, WorkspaceError


@pytest.mark.parametrize(
    "contents",
    [b'{"10.1234/old":', b'{"doi":"\xff"}', b"[]", b'{"10.1234/old": null}'],
    ids=["truncated", "invalid-utf8", "not-a-mapping", "invalid-record"],
)
def test_damaged_index_refuses_to_load(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "doi_index.json"
    path.write_bytes(contents)

    with pytest.raises(WorkspaceError) as error:
        DOIIndex(path)

    assert str(path) in str(error.value)
    assert "backup" in str(error.value)
    assert path.read_bytes() == contents


def test_unreadable_index_refuses_to_load(tmp_path: Path) -> None:
    path = tmp_path / "doi_index.json"
    path.mkdir()  # Opening a directory as a file fails on every platform.
    with pytest.raises(WorkspaceError) as error:
        DOIIndex(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("operation", ["add", "remove", "clear"])
def test_failed_replace_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    path = tmp_path / "doi_index.json"
    index = DOIIndex(path)
    index.add("10.1234/old", "valid/old.xml", "pmc", "search_001")
    old_bytes = path.read_bytes()
    old_entry = index.get("10.1234/old")

    def fail_replace(src, dst):
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            if operation == "add":
                index.add("10.1234/new", "valid/new.xml", "pmc", "search_002")
            elif operation == "remove":
                index.remove("10.1234/old")
            else:
                index.clear()

    assert list(index) == ["10.1234/old"]
    assert index.get("10.1234/old") == old_entry
    assert path.read_bytes() == old_bytes
    assert list(tmp_path.iterdir()) == [path]
    index.add("10.1234/new", "valid/new.xml", "pmc", "search_002")
    assert set(DOIIndex(path)) == {"10.1234/new", "10.1234/old"}


@pytest.mark.parametrize("filename", ["doi_index.json", "workspace.json"])
def test_process_exit_during_json_write(tmp_path: Path, filename: str) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    original = (ws.meta_dir / filename).read_bytes()
    # Exit after bytes reach the OS, without running Python cleanup handlers.
    writer = dedent("""
        import json
        import os
        import sys
        from text_fetch.workspace import Workspace

        def interrupted_dump(data, stream, **kwargs):
            stream.write('{"partial"')
            stream.flush()
            os._exit(73)

        ws = Workspace.load(sys.argv[1])
        json.dump = interrupted_dump
        if sys.argv[2] == "doi_index.json":
            ws.doi_index.remove("10.1234/old")
        else:
            ws.record_duplicate_skip("10.1234/old")
    """)
    result = subprocess.run(
        [sys.executable, "-c", writer, str(tmp_path), filename],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 73, result.stderr
    assert (ws.meta_dir / filename).read_bytes() == original

    reopened = Workspace.load(tmp_path)
    assert reopened.has_doi("10.1234/old")
    assert reopened.manifest.statistics["duplicates_skipped"] == 0
    reopened.add_file("<article/>", "10.1234/new", "pmc", "search_002", True)
    assert set(Workspace.load(tmp_path).doi_index) == {"10.1234/old", "10.1234/new"}


def test_failed_manifest_save_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = Workspace.init(tmp_path)
    ws.update_source_record("pmc", 2)
    original = ws.manifest.to_dict()

    def fail_replace(src, dst):
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            ws.update_source_record("pmc", 1)

    assert ws.manifest.to_dict() == original
    ws.update_source_record("pmc", 1)
    assert Workspace.load(tmp_path).manifest.source_records["pmc"].papers_fetched == 3


def test_first_lookup_sees_additions_since_workspace_opened(tmp_path: Path) -> None:
    first = Workspace.init(tmp_path)
    first.add_file("<article/>", "10.1234/seed", "pmc", "search_001", True)
    second = Workspace.load(tmp_path)

    first.add_file("<article/>", "10.1234/first", "pmc", "search_001", True)
    second.add_file("<article/>", "10.1234/second", "pmc", "search_002", True)

    assert set(Workspace.load(tmp_path).doi_index) == {
        "10.1234/seed",
        "10.1234/first",
        "10.1234/second",
    }


@pytest.mark.parametrize("filename", ["doi_index.json", "workspace.json"])
def test_read_only_metadata_is_preserved(tmp_path: Path, filename: str) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    path = ws.meta_dir / filename
    original = path.read_bytes()
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("current account can write read-only files")
        with pytest.raises(PermissionError):
            if filename == "doi_index.json":
                ws.doi_index.remove("10.1234/old")
            else:
                ws.record_duplicate_skip("10.1234/old")
        assert path.read_bytes() == original
    finally:
        path.chmod(0o644)


def test_corrupt_index_stops_fetch_until_restored(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path / "corpus")
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    path = ws.meta_dir / "doi_index.json"
    backup = path.read_bytes()
    original_manifest = (ws.meta_dir / "workspace.json").read_bytes()
    path.write_bytes(b'{"10.1234/old":')
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "pdf",
            "batch",
            "--dir",
            str(pdfs),
            "--out",
            str(tmp_path / "output"),
            "--workspace",
            str(ws.path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert str(path) in result.output
    assert "backup" in result.output
    assert path.read_bytes() == b'{"10.1234/old":'
    assert (ws.meta_dir / "workspace.json").read_bytes() == original_manifest

    path.write_bytes(backup)
    result = runner.invoke(cli, ["workspace", "status", str(ws.path)])
    assert result.exit_code == 0, result.output
    assert "Unique DOIs: 1" in result.output
