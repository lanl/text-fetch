"""Check the local document importer and its LitKit-facing JATS artifacts."""

import errno
import logging
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from click.testing import CliRunner

from text_fetch import corpus as corpus_module
from text_fetch.cli import cli
from text_fetch.corpus import (
    document_to_jats,
    import_corpus,
    parse_byte_size,
    resolve_slurm_array,
    resolve_staging_dir,
)
from text_fetch.pmc import JATSValidator, ValidationStatus


def test_markdown_headings_lists_and_source_text() -> None:
    markdown = """Gauge & field notes
===================

## Setup

- Level the **base**.
- Read the [dial](https://example.org) at `0°`.

### Reading

> Keep A < B.

```text
# literal code
```
"""
    root = ET.fromstring(document_to_jats(markdown, Path("log.md")))

    assert root.findtext(".//article-title") == "Gauge & field notes"
    assert root.findtext("./body/sec/title") == "Setup"
    assert root.findtext("./body/sec/sec/title") == "Reading"
    assert [p.text for p in root.findall("./body//p")] == [
        "Level the base.",
        "Read the dial at 0°.",
        "Keep A < B.",
        "# literal code",
    ]
    assert root.findtext(".//abstract[@abstract-type='excerpt']/p") == (
        "Level the base. Read the dial at 0°. Keep A < B."
    )


def test_headings_inside_quotes_and_lists_stay_with_their_text() -> None:
    markdown = (
        "> # Quoted title\n> Quoted text.\n\n# Field notes\n\n"
        "1. ## Daily task\n\nFinal observation."
    )
    root = ET.fromstring(document_to_jats(markdown, Path("notes.md")))
    assert root.findtext(".//article-title") == "Field notes"
    assert [sec.text for sec in root.findall("./body//sec/title")] == ["Field notes"]
    assert [p.text for p in root.findall("./body//p")] == [
        "Quoted title",
        "Quoted text.",
        "Daily task",
        "Final observation.",
    ]


@pytest.mark.parametrize(
    ("filename", "observations"),
    [
        ("notes.md", "Field notes\n\n- Temperature: twelve degrees."),
        ("notes.txt", "Gauge: brass\nLocation: orchard"),
    ],
)
def test_thematic_breaks_preserve_observations(
    filename: str, observations: str
) -> None:
    root = ET.fromstring(
        document_to_jats(f"---\n{observations}\n---\n\nMore text.", Path(filename))
    )
    body = root.find("body")
    assert body is not None
    body_text = " ".join(body.itertext())
    assert "More text." in body_text
    for line in observations.splitlines():
        assert line.removeprefix("- ") in body_text


def test_import_archive_with_duplicate_basenames_and_short_paragraphs(
    tmp_path: Path,
) -> None:
    notes = tmp_path / "notes"
    (notes / "east").mkdir(parents=True)
    (notes / "west").mkdir()
    (notes / "east/setup.md").write_text(
        "---\ntitle: East setup\nsummary: >-\n  Prepare the\n  eastern gauge.\n---\n"
        "# Checklist\n\nLevel the base.\n",
        encoding="utf-8",
    )
    (notes / "west/setup.md").write_text(
        "# West setup\n\nZero the dial.", encoding="utf-8"
    )
    (notes / "readings.TXT").write_bytes(
        "\ufeff2 mm & rising.\r\n\r\nDone.\r\n".encode()
    )
    (notes / "ignored.xml").write_text("<article/>")
    output = tmp_path / "tars" / "field-notes.tar.gz"

    result = CliRunner().invoke(
        cli, ["corpus", "import", str(notes), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {
            "east/setup.md.xml",
            "west/setup.md.xml",
            "readings.TXT.xml",
        }
        records = {}
        for item in archive:
            stream = archive.extractfile(item)
            assert stream is not None
            xml = stream.read()
            assert (
                JATSValidator().validate(xml.decode()).status == ValidationStatus.VALID
            )
            records[item.name] = ET.fromstring(xml)

    east = records["east/setup.md.xml"]
    assert (
        east.findtext(".//article-id[@pub-id-type='publisher-id']") == "east/setup.md"
    )
    assert east.findtext(".//article-title") == "East setup"
    assert east.findtext(".//abstract/p") == "Prepare the eastern gauge."
    assert east.findtext("./body/sec/title") == "Checklist"
    assert east.findtext("./body/sec/p") == "Level the base."
    txt = records["readings.TXT.xml"]
    assert txt.findtext(".//article-title") == "readings"
    assert [p.text for p in txt.findall("./body/p")] == ["2 mm & rising.", "Done."]


def test_single_txt_to_xml_preserves_body_beyond_stage_one_excerpt(
    tmp_path: Path,
) -> None:
    note = tmp_path / "procedure.txt"
    paragraph = "word " * 100 + "last word."
    note.write_text(paragraph + "\n\n# Literal text.", encoding="utf-8")
    output = tmp_path / "procedure.xml"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(note), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    root = ET.parse(output)
    assert root.findtext(".//abstract/p") == " ".join(["word"] * 100)
    assert [p.text for p in root.findall("./body/p")] == [paragraph, "# Literal text."]


@pytest.mark.parametrize("bad", [b"# Only a heading\n", b"\xff", b"bad\x00text"])
def test_strict_failed_import_identifies_bad_file_and_keeps_previous_archive(
    tmp_path: Path, bad: bytes
) -> None:
    (tmp_path / "a.txt").write_text("A valid note.")
    output = tmp_path / "corpus.tar.gz"
    args = ["corpus", "import", str(tmp_path), "--out", str(output), "--strict"]
    runner = CliRunner()
    assert runner.invoke(cli, args).exit_code == 0
    original = output.read_bytes()
    (tmp_path / "b.md").write_bytes(bad)
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
    assert "b.md" in result.output
    assert output.read_bytes() == original


@pytest.mark.parametrize(
    ("bad", "expected_reason"),
    [
        (b"# Only a heading\n", "no body text"),
        (b"\xff", "invalid UTF-8"),
        (b"bad\x00text", "binary or NUL bytes"),
        (b"---\ntitle: [unclosed\n---\n\nBody.\n", "invalid YAML front matter"),
    ],
)
def test_default_folder_import_skips_bad_files_and_summarizes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad: bytes,
    expected_reason: str,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("A valid note.", encoding="utf-8")
    (docs / "b.md").write_bytes(bad)
    output = tmp_path / "corpus.tar.gz"

    with caplog.at_level(logging.WARNING, logger="text_fetch.corpus"):
        result = CliRunner().invoke(
            cli, ["corpus", "import", str(docs), "--out", str(output)]
        )
    assert result.exit_code == 0, result.output
    assert "b.md" in result.output
    assert expected_reason in result.output
    assert "Imported 1 document" in result.output
    assert any(
        "b.md" in rec.message and expected_reason in rec.message
        for rec in caplog.records
    )
    with tarfile.open(output) as archive:
        assert archive.getnames() == ["a.txt.xml"]


def test_fault_tolerant_import_handles_unreadable_file_and_groups_many_issues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.txt").write_text("Valid entry.", encoding="utf-8")
    (docs / "empty1.md").write_text("# Heading only\n", encoding="utf-8")
    (docs / "empty2.md").write_text("# Another heading\n", encoding="utf-8")
    (docs / "bad_utf8.txt").write_bytes(b"\xff\xfe")
    secret = docs / "locked.txt"
    secret.write_text("Restricted.", encoding="utf-8")

    orig_read_text = Path.read_text

    def deny_locked(self: Path, *args, **kwargs):
        if self == secret:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_locked)

    output = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "locked.txt" in result.output
    assert "unreadable file" in result.output
    assert "2 skipped, 2 failed" in result.output
    assert "2 no body text" in result.output
    with tarfile.open(output, "r:") as archive:
        assert archive.getnames() == ["good.txt.xml"]


@pytest.mark.skipif(os.name == "nt", reason="symlinks require privileges on Windows")
def test_dangling_symlink_is_skipped_in_fault_tolerant_mode(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.txt").write_text("Readable note.", encoding="utf-8")
    (docs / "broken.pdf").symlink_to(docs / "missing-target.pdf")

    output = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "broken.pdf" in result.output
    assert "unreadable file" in result.output
    with tarfile.open(output, "r:") as archive:
        assert archive.getnames() == ["good.txt.xml"]


def test_all_failed_single_rank_folder_preserves_existing_archive(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.txt").write_text("Good.", encoding="utf-8")
    output = tmp_path / "corpus.tar"
    runner = CliRunner()
    assert (
        runner.invoke(
            cli, ["corpus", "import", str(docs), "--out", str(output)]
        ).exit_code
        == 0
    )
    original = output.read_bytes()

    (docs / "good.txt").unlink()
    (docs / "bad.txt").write_bytes(b"\xff")
    result = runner.invoke(cli, ["corpus", "import", str(docs), "--out", str(output)])
    assert result.exit_code != 0
    assert "No documents could be imported" in result.output
    assert output.read_bytes() == original

    # Single-rank --out-dir where all files fail also fails without emitting shards/manifest.
    shards_dir = tmp_path / "all_bad_shards"
    manifest = shards_dir / "corpus.manifest"
    r_dir = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--manifest",
            str(manifest),
        ],
    )
    assert r_dir.exit_code != 0
    assert "No documents could be imported" in r_dir.output
    assert list(shards_dir.glob("*.tar")) == []
    assert not manifest.exists()


def test_real_cli_stderr_emits_each_bad_file_once(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.txt").write_text("Valid note.", encoding="utf-8")
    (docs / "bad.txt").write_bytes(b"\xff")
    out = tmp_path / "corpus.tar"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from text_fetch.cli import cli; cli()",
            "corpus",
            "import",
            str(docs),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stderr_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert stderr_lines == ["Failed bad.txt: invalid UTF-8"]
    assert "Imported 1 document" in proc.stdout


def test_unreadable_directory_keeps_previous_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "visible.txt").write_text("Visible note.")
    private = tmp_path / "field"
    private.mkdir()
    (private / "note.md").write_text("Field observation.")
    output = tmp_path / "corpus.tgz"
    args = ["corpus", "import", str(tmp_path), "--out", str(output)]
    runner = CliRunner()
    assert runner.invoke(cli, args).exit_code == 0
    original = output.read_bytes()

    # Simulate a real enumeration failure even on Windows or when running as root.
    scandir = os.scandir

    def deny_field_directory(path):
        if path == private or path == str(private):
            raise PermissionError(errno.EACCES, "Permission denied", str(private))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny_field_directory)
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
    assert repr(str(private)) in result.output
    assert output.read_bytes() == original


def test_archive_preserves_subsecond_edits_for_litkit_updates(tmp_path: Path) -> None:
    note = tmp_path / "field.txt"
    output = tmp_path / "corpus.tar.gz"
    args = ["corpus", "import", str(note), "--out", str(output)]
    runner = CliRunner()
    sizes = []
    for content, timestamp in [
        ("Reading 1.", 1700000000.25),
        ("Reading 2.", 1700000000.75),
    ]:
        note.write_text(content)
        os.utime(note, (timestamp, timestamp))
        assert runner.invoke(cli, args).exit_code == 0
        with tarfile.open(output) as archive:
            member = archive.getmember("field.txt.xml")
            assert member.mtime == timestamp
            sizes.append(member.size)
    assert sizes[0] == sizes[1]


def test_uncompressed_tar_output_preserves_subsecond_mtime_and_valid_jats(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    note = docs / "note.txt"
    note.write_text("Uncompressed tar body text.", encoding="utf-8")
    timestamp = 1700000000.5
    os.utime(note, (timestamp, timestamp))

    output = tmp_path / "corpus.tar"
    result = CliRunner().invoke(
        cli, ["corpus", "import", str(docs), "--out", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert output.name.endswith(".tar")
    # Confirm raw uncompressed tar (not gzip magic bytes).
    assert not output.read_bytes().startswith(b"\x1f\x8b")
    with tarfile.open(output, "r:") as archive:
        member = archive.getmember("note.txt.xml")
        assert member.mtime == timestamp
        stream = archive.extractfile(member)
        assert stream is not None
        xml = stream.read().decode("utf-8")
        assert JATSValidator().validate(xml).status == ValidationStatus.VALID


def test_out_dir_sharding_by_shard_size_and_manifest(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    for idx in range(5):
        target = docs / "sub" / f"doc_{idx:02d}.txt"
        target.write_text(f"Document {idx} body paragraph.", encoding="utf-8")

    shards_dir = tmp_path / "shards"
    manifest = shards_dir / "corpus.manifest"
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--shard-size",
            "2",
            "--manifest",
            str(manifest),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Imported 5 documents into 3 shards" in result.output

    shard_files = sorted(shards_dir.glob("*.tar"))
    assert [p.name for p in shard_files] == [
        "corpus-00000.tar",
        "corpus-00001.tar",
        "corpus-00002.tar",
    ]
    # Uncompressed tar files
    for shard in shard_files:
        assert not shard.read_bytes().startswith(b"\x1f\x8b")

    manifest_lines = manifest.read_text(encoding="utf-8").splitlines()
    assert manifest_lines == [
        "corpus-00000.tar",
        "corpus-00001.tar",
        "corpus-00002.tar",
    ]
    # Verify manifest entries resolve identically to litkit's iter_tar_paths.
    resolved = [(manifest.parent / line).resolve() for line in manifest_lines]
    assert resolved == [p.resolve() for p in shard_files]

    counts = []
    members: list[str] = []
    for shard in shard_files:
        with tarfile.open(shard, "r:") as archive:
            names = archive.getnames()
            counts.append(len(names))
            members.extend(names)
    assert counts == [2, 2, 1]
    assert members == [f"sub/doc_{idx:02d}.txt.xml" for idx in range(5)]


def test_out_dir_sharding_by_shard_bytes_and_oversized_single_doc(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    for idx in range(4):
        (docs / f"d{idx}.txt").write_text(f"Short note {idx}.", encoding="utf-8")
    # Large document exceeding shard-bytes should still get its own shard.
    (docs / "d4_large.txt").write_text("Large " * 2000, encoding="utf-8")

    shards_dir = tmp_path / "shards"
    # Each short JATS tar member is ~2048 bytes + 1024 EOF = ~3072 for 1 doc, ~5120 for 2 docs.
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--shard-bytes",
            "6K",
            "--shard-prefix",
            "notes",
        ],
    )
    assert result.exit_code == 0, result.output
    shard_files = sorted(shards_dir.glob("notes-*.tar"))
    assert len(shard_files) >= 3
    all_members: list[str] = []
    for shard in shard_files:
        with tarfile.open(shard, "r:") as archive:
            names = archive.getnames()
            assert len(names) >= 1
            all_members.extend(names)
    assert all_members == [
        "d0.txt.xml",
        "d1.txt.xml",
        "d2.txt.xml",
        "d3.txt.xml",
        "d4_large.txt.xml",
    ]


def test_out_dir_formats_and_external_manifest_paths(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Alpha.", encoding="utf-8")
    (docs / "b.txt").write_text("Beta.", encoding="utf-8")

    shards_dir = tmp_path / "workspace" / "shards"
    parent_manifest = tmp_path / "workspace" / "corpus.manifest"
    res = import_corpus(
        docs,
        out_dir=shards_dir,
        archive_format="tar.gz",
        shard_size=1,
        manifest=parent_manifest,
    )
    assert res.imported == 2
    assert [p.name for p in res.outputs] == [
        "corpus-00000.tar.gz",
        "corpus-00001.tar.gz",
    ]
    assert res.outputs[0].read_bytes().startswith(b"\x1f\x8b")
    assert parent_manifest.read_text(encoding="utf-8").splitlines() == [
        "shards/corpus-00000.tar.gz",
        "shards/corpus-00001.tar.gz",
    ]

    # Manifest in an unrelated directory uses absolute POSIX paths.
    other_manifest = tmp_path / "elsewhere" / "list.manifest"
    res2 = import_corpus(
        docs,
        out_dir=tmp_path / "tgz_shards",
        archive_format="tgz",
        manifest=other_manifest,
    )
    assert [p.name for p in res2.outputs] == ["corpus-00000.tgz"]
    lines = other_manifest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert Path(lines[0]).resolve() == res2.outputs[0].resolve()


def test_deterministic_rank_partitioning_without_write_contention(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    (docs / "a").mkdir(parents=True)
    (docs / "b").mkdir(parents=True)
    expected_names = set()
    for i in range(10):
        sub = "a" if i % 2 == 0 else "b"
        p = docs / sub / f"file_{i:02d}.txt"
        p.write_text(f"Observation {i}.", encoding="utf-8")
        expected_names.add(f"{sub}/file_{i:02d}.txt.xml")

    shared_out = tmp_path / "shared_shards"
    world_size = 3
    per_rank_members: list[set[str]] = []
    all_shard_paths: list[Path] = []

    for rank in range(world_size):
        manifest = shared_out / f"rank_{rank}.manifest"
        result = CliRunner().invoke(
            cli,
            [
                "corpus",
                "import",
                str(docs),
                "--out-dir",
                str(shared_out),
                "--shard-size",
                "2",
                "--rank",
                str(rank),
                "--world-size",
                str(world_size),
                "--manifest",
                str(manifest),
            ],
        )
        assert result.exit_code == 0, result.output
        assert f"rank {rank}/{world_size}" in result.output

        rank_shards = [
            (manifest.parent / line).resolve()
            for line in manifest.read_text(encoding="utf-8").splitlines()
        ]
        all_shard_paths.extend(rank_shards)
        rank_members: set[str] = set()
        for shard in rank_shards:
            assert f"-rank{rank:04d}-" in shard.name
            with tarfile.open(shard, "r:") as archive:
                rank_members.update(archive.getnames())
        per_rank_members.append(rank_members)

    # All shard filenames are unique (no collisions across ranks).
    assert len(all_shard_paths) == len(set(all_shard_paths))
    # Partitions are pairwise disjoint and their union is the complete corpus.
    for i in range(world_size):
        for j in range(i + 1, world_size):
            assert per_rank_members[i].isdisjoint(per_rank_members[j])
    assert set().union(*per_rank_members) == expected_names
    # Balanced counts (10 docs across 3 ranks -> 4, 3, 3).
    assert sorted(len(m) for m in per_rank_members) == [3, 3, 4]

    # Determinism: re-running rank 1 into a fresh dir produces identical names & members.
    repeat_out = tmp_path / "repeat"
    res_repeat = import_corpus(
        docs, out_dir=repeat_out, shard_size=2, rank=1, world_size=world_size
    )
    repeat_members: set[str] = set()
    for shard in res_repeat.outputs:
        with tarfile.open(shard, "r:") as archive:
            repeat_members.update(archive.getnames())
    assert repeat_members == per_rank_members[1]


def test_rank_with_zero_assigned_or_all_bad_files_in_multi_rank_mode(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "0_good.txt").write_text("Valid note.", encoding="utf-8")
    (docs / "1_bad.txt").write_bytes(b"\xff")

    # Rank 2 of 3 gets 0 assigned files -> clean exit 0, empty manifest, no shards.
    shards_dir = tmp_path / "shards"
    m_empty = shards_dir / "rank2.manifest"
    res_empty = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--rank",
            "2",
            "--world-size",
            "3",
            "--manifest",
            str(m_empty),
        ],
    )
    assert res_empty.exit_code == 0, res_empty.output
    assert "0 assigned" in res_empty.output
    assert m_empty.read_text(encoding="utf-8") == ""
    assert list(shards_dir.glob("*.tar")) == []

    # Rank 1 of 2 gets only 1_bad.txt -> non-strict exits 0 with 0 shards & warning.
    m_bad = shards_dir / "rank1.manifest"
    res_bad = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--rank",
            "1",
            "--world-size",
            "2",
            "--manifest",
            str(m_bad),
        ],
    )
    assert res_bad.exit_code == 0, res_bad.output
    assert "1_bad.txt" in res_bad.output
    assert m_bad.read_text(encoding="utf-8") == ""
    assert list(shards_dir.glob("*.tar")) == []

    # With --strict, rank 1 fails fast.
    res_strict = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards_dir),
            "--rank",
            "1",
            "--world-size",
            "2",
            "--strict",
        ],
    )
    assert res_strict.exit_code != 0


def test_slurm_array_env_resolution_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve_slurm_array(
        {"SLURM_ARRAY_TASK_ID": "2", "SLURM_ARRAY_TASK_COUNT": "4"}
    ) == (2, 4)
    assert resolve_slurm_array(
        {
            "SLURM_ARRAY_TASK_ID": "3",
            "SLURM_ARRAY_TASK_COUNT": "4",
            "SLURM_ARRAY_TASK_MIN": "1",
        }
    ) == (2, 4)
    assert resolve_slurm_array(
        {
            "SLURM_ARRAY_TASK_ID": "4",
            "SLURM_ARRAY_TASK_COUNT": "3",
            "SLURM_ARRAY_TASK_MIN": "0",
            "SLURM_ARRAY_TASK_STEP": "2",
        }
    ) == (2, 3)

    with pytest.raises(ValueError, match="SLURM_ARRAY_TASK_ID"):
        resolve_slurm_array({"SLURM_ARRAY_TASK_COUNT": "4"})
    with pytest.raises(ValueError, match="Invalid SLURM"):
        resolve_slurm_array(
            {"SLURM_ARRAY_TASK_ID": "abc", "SLURM_ARRAY_TASK_COUNT": "4"}
        )
    with pytest.raises(ValueError, match="outside"):
        resolve_slurm_array({"SLURM_ARRAY_TASK_ID": "5", "SLURM_ARRAY_TASK_COUNT": "4"})
    with pytest.raises(ValueError, match="align"):
        resolve_slurm_array(
            {
                "SLURM_ARRAY_TASK_ID": "3",
                "SLURM_ARRAY_TASK_COUNT": "3",
                "SLURM_ARRAY_TASK_MIN": "0",
                "SLURM_ARRAY_TASK_STEP": "2",
            }
        )

    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(4):
        (docs / f"doc_{i}.txt").write_text(f"Text {i}.", encoding="utf-8")

    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    monkeypatch.delenv("SLURM_ARRAY_TASK_MIN", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_TASK_STEP", raising=False)

    shards = tmp_path / "slurm_shards"
    result = CliRunner().invoke(
        cli,
        ["corpus", "import", str(docs), "--out-dir", str(shards), "--slurm-array"],
    )
    assert result.exit_code == 0, result.output
    assert "rank 1/2" in result.output
    shard = shards / "corpus-rank0001-shard00000.tar"
    assert shard.exists()
    with tarfile.open(shard, "r:") as archive:
        assert archive.getnames() == ["doc_1.txt.xml", "doc_3.txt.xml"]


def test_staging_dir_precedence_and_local_ssd_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit"
    local_ssd = tmp_path / "local_ssd"
    tmpdir = tmp_path / "tmpdir"
    fallback = tmp_path / "fallback"

    assert (
        resolve_staging_dir(
            explicit,
            fallback,
            env={"LOCAL_SSD": str(local_ssd), "TMPDIR": str(tmpdir)},
        )
        == explicit
    )
    assert (
        resolve_staging_dir(
            None,
            fallback,
            env={"LOCAL_SSD": str(local_ssd), "TMPDIR": str(tmpdir)},
        )
        == local_ssd
    )
    assert (
        resolve_staging_dir(
            None, fallback, env={"LOCAL_SSD": "  ", "TMPDIR": str(tmpdir)}
        )
        == tmpdir
    )
    assert resolve_staging_dir(None, fallback, env={}) == fallback

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        resolve_staging_dir(not_a_dir, fallback, env={})

    # Verify CLI --tmp-dir actually stages inside that directory and cleans up.
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Staged locally.", encoding="utf-8")
    stage_root = tmp_path / "nvme_scratch"
    seen_dirs: list[Path] = []
    orig_publish = corpus_module._publish_file

    def spy_publish(staged: Path, destination: Path) -> None:
        seen_dirs.append(staged.parent)
        orig_publish(staged, destination)

    monkeypatch.setattr(corpus_module, "_publish_file", spy_publish)
    out = tmp_path / "shared" / "corpus.tar"
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(out),
            "--tmp-dir",
            str(stage_root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(seen_dirs) == 1
    assert seen_dirs[0].parent == stage_root
    # Staging directory cleaned up after run.
    assert list(stage_root.iterdir()) == []

    # Empty --tmp-dir "" falls back to LOCAL_SSD instead of staging in CWD.
    ssd_root = tmp_path / "env_ssd"
    monkeypatch.setenv("LOCAL_SSD", str(ssd_root))
    seen_dirs.clear()
    out2 = tmp_path / "shared" / "corpus2.tar"
    result2 = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(out2),
            "--tmp-dir",
            "",
        ],
    )
    assert result2.exit_code == 0, result2.output
    assert len(seen_dirs) == 1
    assert seen_dirs[0].parent == ssd_root


def test_cross_device_atomic_publish_handles_exdev_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Cross-device document.", encoding="utf-8")
    stage_root = tmp_path / "local_nvme"
    shared_dir = tmp_path / "shared_nfs"
    out = shared_dir / "corpus.tar"

    orig_replace = os.replace
    exdev_calls = 0

    def simulate_exdev(
        src: os.PathLike[str] | str, dst: os.PathLike[str] | str
    ) -> None:
        nonlocal exdev_calls
        src_p, dst_p = Path(src), Path(dst)
        if src_p.parent != dst_p.parent:
            exdev_calls += 1
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", simulate_exdev)
    res = import_corpus(docs, out, tmp_dir=stage_root)
    assert res.imported == 1
    assert exdev_calls == 1
    assert out.exists()
    # Cross-device publish preserves normal umask permissions (not 0600 from NamedTemporaryFile).
    if os.name != "nt":
        probe = tmp_path / "umask_probe.tar"
        probe.write_bytes(b"")
        expected_mode = stat.S_IMODE(probe.stat().st_mode)
        assert stat.S_IMODE(out.stat().st_mode) == expected_mode
    # No leftover hidden temp files in destination or staging dir.
    assert [p.name for p in shared_dir.iterdir()] == ["corpus.tar"]
    assert list(stage_root.iterdir()) == []
    with tarfile.open(out, "r:") as archive:
        assert archive.getnames() == ["a.txt.xml"]

    # If the cross-device copy fails mid-way, preserve previous archive and clean temp file.
    original_bytes = out.read_bytes()
    (docs / "b.txt").write_text("Second document.", encoding="utf-8")

    def fail_copy(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(corpus_module.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="No space left"):
        import_corpus(docs, out, tmp_dir=stage_root)
    assert out.read_bytes() == original_bytes
    assert [p.name for p in shared_dir.iterdir()] == ["corpus.tar"]


def test_strict_out_dir_publishes_no_partial_shards_on_failure(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "0_ok.txt").write_text("First valid note.", encoding="utf-8")
    (docs / "1_bad.txt").write_bytes(b"\xff")

    shards = tmp_path / "shards"
    manifest = shards / "corpus.manifest"
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(shards),
            "--shard-size",
            "1",
            "--manifest",
            str(manifest),
            "--strict",
        ],
    )
    assert result.exit_code != 0
    assert "1_bad.txt" in result.output
    assert list(shards.glob("*.tar")) == []
    assert not manifest.exists()


def test_parse_byte_size_and_cli_option_validation(tmp_path: Path) -> None:
    assert parse_byte_size(1024) == 1024
    assert parse_byte_size("1024") == 1024
    assert parse_byte_size("512B") == 512
    assert parse_byte_size("2K") == 2048
    assert parse_byte_size("2KiB") == 2048
    assert parse_byte_size("2KB") == 2000
    assert parse_byte_size("1.5M") == int(1.5 * 1024**2)
    assert parse_byte_size("1G") == 1024**3
    for bad in [0, -5, True, "", "0M", "5XB", "abc", "9" * 400 + "T"]:
        with pytest.raises(ValueError):
            parse_byte_size(bad)  # type: ignore[arg-type]

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Valid.", encoding="utf-8")
    runner = CliRunner()

    # Neither --out nor --out-dir
    r = runner.invoke(cli, ["corpus", "import", str(docs)])
    assert r.exit_code != 0
    assert "--out" in r.output

    # Both --out and --out-dir
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(tmp_path / "a.tar"),
            "--out-dir",
            str(tmp_path / "d"),
        ],
    )
    assert r.exit_code != 0

    # --shard-size with --out
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(tmp_path / "a.tar"),
            "--shard-size",
            "2",
        ],
    )
    assert r.exit_code != 0
    assert "--out-dir" in r.output

    # --format mismatch with --out
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(tmp_path / "a.tar.gz"),
            "--format",
            "tar",
        ],
    )
    assert r.exit_code != 0

    # --rank without --world-size
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(tmp_path / "d"),
            "--rank",
            "0",
        ],
    )
    assert r.exit_code != 0

    # --slurm-array combined with --rank
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(tmp_path / "d"),
            "--slurm-array",
            "--rank",
            "0",
            "--world-size",
            "2",
        ],
    )
    assert r.exit_code != 0

    # --manifest colliding with --out must fail upfront without clobbering existing file
    out_tar = tmp_path / "same.tar"
    out_tar.write_bytes(b"pre-existing-archive")
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(out_tar),
            "--manifest",
            str(out_tar),
        ],
    )
    assert r.exit_code != 0
    assert "collides" in r.output
    assert out_tar.read_bytes() == b"pre-existing-archive"

    # --manifest colliding with --out-dir shard name fails upfront without creating shards
    collide_dir = tmp_path / "collide_shards"
    r = runner.invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out-dir",
            str(collide_dir),
            "--manifest",
            str(collide_dir / "corpus-00000.tar"),
        ],
    )
    assert r.exit_code != 0
    assert "collides" in r.output
    assert not collide_dir.exists()

    # Invalid --shard-prefix values are rejected
    for bad_prefix in ["", "../evil", "a/b", r"a\b", ".."]:
        r = runner.invoke(
            cli,
            [
                "corpus",
                "import",
                str(docs),
                "--out-dir",
                str(tmp_path / "bad_prefix_out"),
                "--shard-prefix",
                bad_prefix,
            ],
        )
        assert r.exit_code != 0
        assert "shard prefix" in r.output.lower()
