"""Tests for tarball utility functions."""

from __future__ import annotations

import errno
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from text_fetch.cli import cli
from text_fetch.common import (
    build_provenance,
    create_jats_tarball,
    create_tarball_from_files,
    embed_provenance,
    embed_validation_summary,
    find_jats_files,
    read_tarball_provenance,
    validate_and_collect_stats,
)


@pytest.fixture
def sample_output_dir(tmp_path: Path) -> Path:
    """Create a sample output directory structure."""
    # Create valid/ directory with XML files
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    (valid_dir / "PMC123456.xml").write_text("<article>Content 1</article>")
    (valid_dir / "PMC789012.xml").write_text("<article>Content 2</article>")

    # Create incomplete/ directory with XML files
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "PMC999999.xml").write_text("<article>Incomplete</article>")

    # Create manifest.json
    manifest: dict[str, Any] = {
        "papers": [
            {"pmcid": "PMC123456", "title": "Paper 1"},
            {"pmcid": "PMC789012", "title": "Paper 2"},
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    return tmp_path


@pytest.fixture
def unified_output_dir(tmp_path: Path) -> Path:
    """Create a unified fetch output directory structure."""
    # Create pmc/valid/ directory
    pmc_valid = tmp_path / "pmc" / "valid"
    pmc_valid.mkdir(parents=True)
    (pmc_valid / "PMC111111.xml").write_text("<article>PMC 1</article>")
    (pmc_valid / "PMC222222.xml").write_text("<article>PMC 2</article>")

    # Create europepmc/valid/ directory
    epmc_valid = tmp_path / "europepmc" / "valid"
    epmc_valid.mkdir(parents=True)
    (epmc_valid / "PMC333333.xml").write_text("<article>EPMC 1</article>")

    # Create pmc/incomplete/ directory
    pmc_incomplete = tmp_path / "pmc" / "incomplete"
    pmc_incomplete.mkdir(parents=True)
    (pmc_incomplete / "PMC444444.xml").write_text("<article>Incomplete</article>")

    # Create _duplicates/ directory (should be excluded)
    duplicates = tmp_path / "_duplicates"
    duplicates.mkdir()
    (duplicates / "duplicate.xml").write_text("<article>Dup</article>")

    # Create manifest.json
    manifest: dict[str, list[Any]] = {"papers": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    return tmp_path


@pytest.mark.parametrize("existing", [False, True])
def test_concurrent_tarball_only_writers_keep_the_losing_input(
    tmp_path, monkeypatch, existing
):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    from click import ClickException

    from text_fetch.cli import _common

    destination = tmp_path / "shared.tar.gz"
    if existing:
        with tarfile.open(destination, "w:gz"):
            pass
    writers = [tmp_path / "first", tmp_path / "second"]
    for root in writers:
        valid = root / "pmc" / "valid"
        valid.mkdir(parents=True)
        (valid / f"{root.name}.xml").write_bytes(root.name.encode())

    verified = threading.Barrier(2, timeout=10)
    verify = _common.verify_tarball_articles

    def both_verified(*args):
        result = verify(*args)
        verified.wait()
        return result

    monkeypatch.setattr(_common, "verify_tarball_articles", both_verified)

    # Widen the interval between checking the destination and renaming.
    # Without serialized publication, both writers pass the check.
    replacing = threading.Barrier(2, timeout=0.5)
    replace = Path.replace

    def simultaneous_replace(path, target):
        if target == destination:
            with suppress(threading.BrokenBarrierError):
                replacing.wait()
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", simultaneous_replace)

    def fetch(root):
        try:
            _common.handle_tarball_creation(
                str(root),
                True,
                str(destination),
                {},
                None,
                "text-fetch fetch",
                "pmc",
                cleanup_sources=["pmc"],
            )
        except ClickException as exc:
            assert "while writing" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(fetch, writers))
    assert sorted(results) == [False, True]
    with tarfile.open(destination) as archive:
        for root, published in zip(writers, results, strict=True):
            name = f"pmc/valid/{root.name}.xml"
            if published:
                assert archive.extractfile(name).read() == root.name.encode()
                assert not (root / name).exists()
            else:
                assert name not in archive.getnames()
                assert (root / name).read_bytes() == root.name.encode()


class TestCreateJatsTarball:
    """Tests for create_jats_tarball function."""

    @pytest.mark.parametrize("layout", ["jats", "flat"])
    @pytest.mark.parametrize("alias", ["same-path", "hard-link", "symbolic-link"])
    @pytest.mark.parametrize("sidecar", [False, True], ids=["article", "sidecar"])
    def test_destination_must_not_alias_an_input(
        self, tmp_path, layout, alias, sidecar
    ):
        articles = tmp_path / "valid"
        articles.mkdir()
        xml = articles / "PMC1.xml"
        xml.write_bytes(b"<article>Only copy</article>")
        metadata = tmp_path / ("manifest.json" if layout == "jats" else "notes.csv")
        metadata.write_bytes(b"{}" if layout == "jats" else b"title\nOnly copy\n")
        source = metadata if sidecar else xml
        original = source.read_bytes()
        destination = tmp_path / "alias.tar.gz"
        if alias == "same-path":
            destination = source
        elif alias == "hard-link":
            destination.hardlink_to(source)
        else:
            try:
                destination.symlink_to(source)
            except OSError as exc:
                pytest.skip(f"Symlinks unavailable: {exc}")

        with pytest.raises(ValueError, match="Archive destination") as error:
            if layout == "jats":
                create_jats_tarball(tmp_path, destination)
            else:
                create_tarball_from_files([xml], destination, csv_path=metadata)

        assert str(source) in str(error.value)
        assert source.read_bytes() == destination.read_bytes() == original
        assert destination.samefile(source)

    def test_basic_tarball_creation(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test basic tarball creation from valid/ directory."""
        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(sample_output_dir, tarball_path)

        assert tarball_path.exists()
        assert stats["files_included"] == 2
        assert stats["valid_count"] == 2
        assert stats["incomplete_count"] == 0
        assert stats["bytes"] > 0
        assert "root" in stats["sources"]

    def test_excludes_incomplete_by_default(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test that incomplete/ files are excluded by default."""
        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(sample_output_dir, tarball_path)

        # Check tarball contents
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert "valid/PMC123456.xml" in names
            assert "valid/PMC789012.xml" in names
            assert "incomplete/PMC999999.xml" not in names

        assert stats["incomplete_count"] == 0

    def test_includes_incomplete_when_requested(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test that incomplete/ files are included when requested."""
        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(
            sample_output_dir, tarball_path, include_incomplete=True
        )

        # Check tarball contents
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert "incomplete/PMC999999.xml" in names

        assert stats["incomplete_count"] == 1
        assert stats["files_included"] == 3

    def test_includes_manifest(self, sample_output_dir: Path, tmp_path: Path) -> None:
        """Test that manifest.json is included."""
        tarball_path = tmp_path / "corpus.tar.gz"

        create_jats_tarball(sample_output_dir, tarball_path)

        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert "manifest.json" in names

            # Verify manifest content
            manifest_file = tar.extractfile("manifest.json")
            assert manifest_file is not None
            manifest = json.load(manifest_file)
            assert "papers" in manifest

    def test_unified_fetch_structure(
        self, unified_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test tarball creation from unified fetch structure."""
        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(unified_output_dir, tarball_path)

        # Check tarball contents
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert "pmc/valid/PMC111111.xml" in names
            assert "pmc/valid/PMC222222.xml" in names
            assert "europepmc/valid/PMC333333.xml" in names
            # _duplicates should be excluded
            assert "_duplicates/duplicate.xml" not in names
            # incomplete should be excluded by default
            assert "pmc/incomplete/PMC444444.xml" not in names

        assert stats["files_included"] == 3
        assert stats["valid_count"] == 3
        assert "pmc" in stats["sources"]
        assert "europepmc" in stats["sources"]

    def test_compression_gz(self, sample_output_dir: Path, tmp_path: Path) -> None:
        """Test gzip compression."""
        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(sample_output_dir, tarball_path, compression="gz")

        assert tarball_path.exists()
        # Verify it's valid gzip
        with tarfile.open(tarball_path, "r:gz") as tar:
            assert len(tar.getnames()) > 0
        assert stats["bytes"] > 0

    def test_compression_bz2(self, sample_output_dir: Path, tmp_path: Path) -> None:
        """Test bzip2 compression."""
        tarball_path = tmp_path / "corpus.tar.bz2"

        stats = create_jats_tarball(sample_output_dir, tarball_path, compression="bz2")

        assert tarball_path.exists()
        # Verify it's valid bzip2
        with tarfile.open(tarball_path, "r:bz2") as tar:
            assert len(tar.getnames()) > 0
        assert stats["bytes"] > 0

    def test_compression_none(self, sample_output_dir: Path, tmp_path: Path) -> None:
        """Test no compression."""
        tarball_path = tmp_path / "corpus.tar"

        stats = create_jats_tarball(sample_output_dir, tarball_path, compression="none")

        assert tarball_path.exists()
        # Verify it's valid uncompressed tar
        with tarfile.open(tarball_path, "r") as tar:
            assert len(tar.getnames()) > 0
        assert stats["bytes"] > 0

    def test_empty_valid_directory(self, tmp_path: Path) -> None:
        """Test with empty valid/ directory."""
        valid_dir = tmp_path / "output" / "valid"
        valid_dir.mkdir(parents=True)

        tarball_path = tmp_path / "corpus.tar.gz"

        stats = create_jats_tarball(tmp_path / "output", tarball_path)

        assert tarball_path.exists()
        assert stats["files_included"] == 0
        assert stats["valid_count"] == 0


class TestEmbedProvenance:
    """Tests for embed_provenance function."""

    def test_embed_provenance_basic(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test basic provenance embedding."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        provenance = {
            "text_fetch_version": "0.1.9",
            "fetch_timestamp": "2025-01-22T10:30:00Z",
            "command": "text-fetch pmc fetch --query test",
        }

        embed_provenance(tarball_path, None, provenance)

        # Verify embedded content
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert ".text-fetch/provenance.json" in names

            prov_file = tar.extractfile(".text-fetch/provenance.json")
            assert prov_file is not None
            embedded = json.load(prov_file)
            assert embedded["text_fetch_version"] == "0.1.9"

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
    @pytest.mark.parametrize("mode", [0o600, 0o640])
    def test_metadata_rewrite_preserves_permissions(self, sample_output_dir, mode):
        archive = sample_output_dir / "private.tar.gz"
        create_jats_tarball(sample_output_dir, archive)
        archive.chmod(mode)
        embed_provenance(archive, None, {})
        assert archive.stat().st_mode & 0o777 == mode
        embed_validation_summary(archive, {})
        assert archive.stat().st_mode & 0o777 == mode

    def test_archive_cannot_replace_its_own_publication_lock(self, tmp_path):
        from text_fetch.common import staged_tarball

        destination = tmp_path / ".text-fetch-archive-publish.lock"
        with (
            pytest.raises(ValueError, match="publication lock"),
            staged_tarball(destination),
        ):
            pytest.fail("reserved destination was accepted")
        assert not destination.exists()

    def test_existing_archive_changed_during_rewrite(
        self, sample_output_dir, monkeypatch
    ):
        from text_fetch import common

        archive = sample_output_dir / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, archive)
        finish_decoding = common._read_tar_trailer

        def concurrent_update(old):
            finish_decoding(old)
            # Model another writer publishing an update before this one commits.
            archive.write_bytes(b"concurrent update")

        monkeypatch.setattr(common, "_read_tar_trailer", concurrent_update)
        with pytest.raises(OSError, match="destination changed"):
            embed_provenance(archive, None, {})
        assert archive.read_bytes() == b"concurrent update"

    def test_corrupt_compression_trailer_preserves_original(self, sample_output_dir):
        archive = sample_output_dir / "damaged.tar.gz"
        create_jats_tarball(sample_output_dir, archive)
        damaged = archive.read_bytes()[:-4]
        archive.write_bytes(damaged)
        before = set(archive.parent.iterdir())
        with pytest.raises(EOFError):
            embed_validation_summary(archive, {})
        assert archive.read_bytes() == damaged
        assert set(archive.parent.iterdir()) == before

    def test_embed_provenance_with_search_config(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test provenance embedding with search config."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        search_config = {
            "query": "hlavacek ws[au]",
            "sources": ["pmc", "europepmc"],
        }
        provenance = {"text_fetch_version": "0.1.9"}

        embed_provenance(tarball_path, search_config, provenance)

        # Verify embedded content
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert ".text-fetch/provenance.json" in names
            assert ".text-fetch/search_config.json" in names

            cfg_file = tar.extractfile(".text-fetch/search_config.json")
            assert cfg_file is not None
            embedded_config = json.load(cfg_file)
            assert embedded_config["query"] == "hlavacek ws[au]"

    def test_embed_provenance_with_fetch_log(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test provenance embedding with fetch log."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        provenance = {"text_fetch_version": "0.1.9"}
        fetch_log = [
            "Fetching PMC123456...",
            "Fetching PMC789012...",
            "Complete: 2 papers fetched",
        ]

        embed_provenance(tarball_path, None, provenance, fetch_log=fetch_log)

        # Verify embedded content
        with tarfile.open(tarball_path, "r:gz") as tar:
            names = tar.getnames()
            assert ".text-fetch/fetch_log.txt" in names

            log_file = tar.extractfile(".text-fetch/fetch_log.txt")
            assert log_file is not None
            log_content = log_file.read().decode("utf-8")
            assert "Fetching PMC123456..." in log_content
            assert "Complete: 2 papers fetched" in log_content

    def test_embed_preserves_original_content(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test that embedding provenance preserves original tarball content."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        # Get original names
        with tarfile.open(tarball_path, "r:gz") as tar:
            original_names = set(tar.getnames())

        provenance = {"text_fetch_version": "0.1.9"}
        embed_provenance(tarball_path, None, provenance)

        # Verify original content is preserved
        with tarfile.open(tarball_path, "r:gz") as tar:
            new_names = set(tar.getnames())
            # Original names should still be present
            for name in original_names:
                assert name in new_names
            # Plus new provenance files
            assert ".text-fetch/provenance.json" in new_names


class TestReadTarballProvenance:
    """Tests for read_tarball_provenance function."""

    def test_read_provenance(self, sample_output_dir: Path, tmp_path: Path) -> None:
        """Test reading embedded provenance."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        original_provenance = {
            "text_fetch_version": "0.1.9",
            "fetch_timestamp": "2025-01-22T10:30:00Z",
        }
        original_config = {"query": "test query"}
        embed_provenance(tarball_path, original_config, original_provenance)

        # Read it back
        config, provenance = read_tarball_provenance(tarball_path)

        assert config is not None
        assert provenance is not None
        assert config["query"] == "test query"
        assert provenance["text_fetch_version"] == "0.1.9"

    def test_read_provenance_no_config(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test reading provenance when no config was embedded."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        provenance = {"text_fetch_version": "0.1.9"}
        embed_provenance(tarball_path, None, provenance)

        config, prov = read_tarball_provenance(tarball_path)

        assert config is None
        assert prov is not None
        assert prov["text_fetch_version"] == "0.1.9"

    def test_read_provenance_tarball_without_provenance(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test reading from tarball without embedded provenance."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        config, provenance = read_tarball_provenance(tarball_path)

        assert config is None
        assert provenance is None

    def test_roundtrip_provenance(
        self, sample_output_dir: Path, tmp_path: Path
    ) -> None:
        """Test full roundtrip of embedding and reading provenance."""
        tarball_path = tmp_path / "corpus.tar.gz"
        create_jats_tarball(sample_output_dir, tarball_path)

        original_config = {
            "query": "test query",
            "sources": ["pmc", "europepmc"],
            "max_results": 100,
        }
        original_provenance = {
            "text_fetch_version": "0.1.9",
            "fetch_timestamp": "2025-01-22T10:30:00Z",
            "statistics": {"total_fetched": 50, "valid": 45},
        }

        embed_provenance(tarball_path, original_config, original_provenance)
        config, provenance = read_tarball_provenance(tarball_path)

        assert config == original_config
        assert provenance == original_provenance


class TestBuildProvenance:
    """Tests for build_provenance function."""

    def test_basic_provenance(self) -> None:
        """Test basic provenance building."""
        stats = {
            "files_included": 10,
            "bytes": 12345,
            "sources": ["pmc", "europepmc"],
        }

        provenance = build_provenance(stats)

        assert "text_fetch_version" in provenance
        assert "fetch_timestamp" in provenance
        assert provenance["statistics"] == stats
        assert provenance["sources_queried"] == ["pmc", "europepmc"]

    def test_provenance_with_command(self) -> None:
        """Test provenance building with command."""
        stats = {"files_included": 5}
        command = "text-fetch pmc fetch --query test"

        provenance = build_provenance(stats, command=command)

        assert provenance["command"] == command

    def test_provenance_with_sources_override(self) -> None:
        """Test provenance building with explicit sources."""
        stats = {"files_included": 5, "sources": ["pmc"]}

        provenance = build_provenance(
            stats, sources_queried=["pmc", "europepmc", "biorxiv"]
        )

        # Explicit sources_queried should override stats["sources"]
        assert provenance["sources_queried"] == ["pmc", "europepmc", "biorxiv"]

    def test_provenance_timestamp_format(self) -> None:
        """Test that timestamp is in ISO format with timezone."""
        stats = {"files_included": 5}

        provenance = build_provenance(stats)

        timestamp = provenance["fetch_timestamp"]
        # Should end with +00:00 or Z for UTC
        assert "+" in timestamp or timestamp.endswith("Z")


# =============================================================================
# v0.2.5: Standalone Tarball Command Tests
# =============================================================================


VALID_JATS = (
    """<?xml version="1.0"?>
<article>
  <front>
    <article-meta>
      <title-group>
        <article-title>Test Article Title</article-title>
      </title-group>
      <abstract><p>Test abstract content that is valid.</p></abstract>
    </article-meta>
  </front>
  <body><p>Test body content that is long enough to pass validation. """
    + ("X" * 800)
    + """</p></body>
</article>"""
)

INCOMPLETE_JATS = """<?xml version="1.0"?>
<article>
  <front>
    <article-meta>
      <title-group>
        <article-title></article-title>
      </title-group>
    </article-meta>
  </front>
  <body></body>
</article>"""


class TestFindJatsFiles:
    """Tests for find_jats_files function."""

    def test_find_jats_files_single_dir(self, tmp_path: Path) -> None:
        """Test finding XML files in single directory."""
        (tmp_path / "file1.xml").write_text("<article/>")
        (tmp_path / "file2.xml").write_text("<article/>")
        (tmp_path / "file3.txt").write_text("not xml")

        files = find_jats_files([tmp_path])

        assert len(files) == 2
        assert all(f.suffix == ".xml" for f in files)

    def test_find_jats_files_multiple_dirs(self, tmp_path: Path) -> None:
        """Test combining files from multiple directories."""
        dir1 = tmp_path / "dir1"
        dir2 = tmp_path / "dir2"
        dir1.mkdir()
        dir2.mkdir()

        (dir1 / "file1.xml").write_text("<article/>")
        (dir2 / "file2.xml").write_text("<article/>")

        files = find_jats_files([dir1, dir2])

        assert len(files) == 2

    def test_find_jats_files_excludes_incomplete(self, tmp_path: Path) -> None:
        """Test that incomplete/ is excluded by default."""
        valid = tmp_path / "valid"
        incomplete = tmp_path / "incomplete"
        valid.mkdir()
        incomplete.mkdir()

        (valid / "good.xml").write_text("<article/>")
        (incomplete / "bad.xml").write_text("<article/>")

        files = find_jats_files([tmp_path], recursive=True, include_incomplete=False)

        assert len(files) == 1
        assert files[0].name == "good.xml"

    def test_find_jats_files_includes_incomplete(self, tmp_path: Path) -> None:
        """Test including incomplete/ when requested."""
        valid = tmp_path / "valid"
        incomplete = tmp_path / "incomplete"
        valid.mkdir()
        incomplete.mkdir()

        (valid / "good.xml").write_text("<article/>")
        (incomplete / "bad.xml").write_text("<article/>")

        files = find_jats_files([tmp_path], recursive=True, include_incomplete=True)

        assert len(files) == 2

    def test_find_jats_files_recursive(self, tmp_path: Path) -> None:
        """Test recursive file discovery."""
        subdir = tmp_path / "a" / "b" / "c"
        subdir.mkdir(parents=True)

        (tmp_path / "root.xml").write_text("<article/>")
        (subdir / "nested.xml").write_text("<article/>")

        # Non-recursive should only find root
        files_non_recursive = find_jats_files([tmp_path], recursive=False)
        assert len(files_non_recursive) == 1
        assert files_non_recursive[0].name == "root.xml"

        # Recursive should find both
        files_recursive = find_jats_files([tmp_path], recursive=True)
        assert len(files_recursive) == 2

    def test_find_jats_files_custom_pattern(self, tmp_path: Path) -> None:
        """Test custom glob pattern."""
        (tmp_path / "file.xml").write_text("<article/>")
        (tmp_path / "file.jats.xml").write_text("<article/>")
        (tmp_path / "file.nxml").write_text("<article/>")

        files = find_jats_files([tmp_path], pattern="*.jats.xml")

        assert len(files) == 1
        assert files[0].name == "file.jats.xml"

    def test_find_jats_files_deduplicates(self, tmp_path: Path) -> None:
        """Test that duplicate paths are deduplicated."""
        (tmp_path / "file.xml").write_text("<article/>")

        # Pass same directory twice
        files = find_jats_files([tmp_path, tmp_path])

        assert len(files) == 1

    def test_find_jats_files_nonexistent_dir(self, tmp_path: Path) -> None:
        """Test handling of non-existent directories."""
        nonexistent = tmp_path / "does_not_exist"

        files = find_jats_files([nonexistent])

        assert len(files) == 0


class TestValidateAndCollectStats:
    """Tests for validate_and_collect_stats function."""

    def test_validate_valid_files(self, tmp_path: Path) -> None:
        """Test validation of valid JATS files."""
        (tmp_path / "valid.xml").write_text(VALID_JATS)

        files = [tmp_path / "valid.xml"]
        stats = validate_and_collect_stats(files, validate=True)

        assert stats["valid_count"] == 1
        assert stats["invalid_count"] == 0
        assert len(stats["valid_files"]) == 1

    def test_validate_incomplete_files(self, tmp_path: Path) -> None:
        """Test validation of incomplete JATS files."""
        (tmp_path / "incomplete.xml").write_text(INCOMPLETE_JATS)

        files = [tmp_path / "incomplete.xml"]
        stats = validate_and_collect_stats(files, validate=True)

        assert stats["valid_count"] == 0
        assert stats["incomplete_count"] == 1
        assert stats["incomplete_files"] == files
        assert stats["invalid_count"] == 0
        assert stats["invalid_files"] == []

    def test_skip_validation(self, tmp_path: Path) -> None:
        """Test that all files pass when validation is skipped."""
        (tmp_path / "file.xml").write_text(INCOMPLETE_JATS)

        files = [tmp_path / "file.xml"]
        stats = validate_and_collect_stats(files, validate=False)

        assert stats["valid_count"] == 1
        assert stats["invalid_count"] == 0

    def test_collects_total_bytes(self, tmp_path: Path) -> None:
        """Test that total bytes are collected."""
        content = "<article>" + "X" * 1000 + "</article>"
        (tmp_path / "file.xml").write_text(content)

        files = [tmp_path / "file.xml"]
        stats = validate_and_collect_stats(files, validate=False)

        assert stats["total_bytes"] > 1000


class TestCreateTarballFromFiles:
    """Tests for create_tarball_from_files function."""

    @pytest.mark.parametrize("link_type", ["symbolic", "hard"])
    def test_linked_inputs_are_self_contained(self, tmp_path, link_type):
        papers = tmp_path / "inputs"
        papers.mkdir()
        source = papers / "source.xml"
        source.write_text(VALID_JATS)
        alias = tmp_path / "alias.xml"
        if link_type == "hard":
            alias.hardlink_to(source)
        else:
            try:
                alias.symlink_to(source)
            except OSError as exc:
                pytest.skip(f"Symlinks unavailable: {exc}")
        archive = tmp_path / "corpus.tar.gz"
        create_tarball_from_files([source, alias], archive)
        with tarfile.open(archive) as tar:
            for member in (source.name, alias.name):
                assert tar.getmember(member).isfile()
                assert tar.extractfile(member).read() == source.read_bytes()

    def test_rejects_member_named_like_metadata_sidecar(self, tmp_path):
        selected = tmp_path / "metadata.csv"
        sidecar = tmp_path / "source.csv"
        selected.write_text("selected article")
        sidecar.write_text("title\nPaper\n")
        output = tmp_path / "out.tar"
        with pytest.raises(ValueError, match="conflicting inputs") as error:
            create_tarball_from_files([selected], output, csv_path=sidecar)
        assert str(selected) in str(error.value) and str(sidecar) in str(error.value)
        assert not output.exists()

    def test_basic_tarball(self, tmp_path: Path) -> None:
        """Test basic tarball creation."""
        xml1 = tmp_path / "file1.xml"
        xml2 = tmp_path / "file2.xml"
        xml1.write_text("<article><title>Test 1</title></article>")
        xml2.write_text("<article><title>Test 2</title></article>")

        output = tmp_path / "corpus.tar.gz"

        stats = create_tarball_from_files(
            files=[xml1, xml2],
            output_path=output,
        )

        assert stats["files_included"] == 2
        assert output.exists()

        # Verify contents
        with tarfile.open(output, "r:gz") as tar:
            names = tar.getnames()
            assert "file1.xml" in names
            assert "file2.xml" in names

    def test_tarball_with_csv(self, tmp_path: Path) -> None:
        """Test tarball creation with CSV metadata."""
        xml = tmp_path / "file.xml"
        csv = tmp_path / "metadata.csv"
        xml.write_text("<article/>")
        csv.write_text("title,doi\nTest,10.1234/test")

        output = tmp_path / "corpus.tar.gz"

        create_tarball_from_files(
            files=[xml],
            output_path=output,
            csv_path=csv,
        )

        with tarfile.open(output, "r:gz") as tar:
            names = tar.getnames()
            assert "metadata.csv" in names

    def test_flat_structure(self, tmp_path: Path) -> None:
        """Test that tarball has flat structure (no subdirectories)."""
        subdir = tmp_path / "some" / "nested" / "path"
        subdir.mkdir(parents=True)
        xml = subdir / "file.xml"
        xml.write_text("<article/>")

        output = tmp_path / "corpus.tar.gz"

        create_tarball_from_files(files=[xml], output_path=output)

        with tarfile.open(output, "r:gz") as tar:
            names = tar.getnames()
            # Should be flat, not include the nested path
            assert "file.xml" in names
            assert "some/nested/path/file.xml" not in names


class TestEmbedValidationSummary:
    """Tests for embed_validation_summary function."""

    def test_embed_validation_summary(self, tmp_path: Path) -> None:
        """Test embedding validation summary in tarball."""
        # Create initial tarball
        xml = tmp_path / "file.xml"
        xml.write_text("<article/>")
        output = tmp_path / "corpus.tar.gz"
        create_tarball_from_files(files=[xml], output_path=output)

        summary = {
            "total_files_scanned": 10,
            "files_included": 8,
            "files_excluded": 2,
            "validation_enabled": True,
        }

        embed_validation_summary(output, summary)

        # Verify embedded content
        with tarfile.open(output, "r:gz") as tar:
            names = tar.getnames()
            assert ".text-fetch/validation_summary.json" in names

            summary_file = tar.extractfile(".text-fetch/validation_summary.json")
            assert summary_file is not None
            embedded = json.load(summary_file)
            assert embedded["total_files_scanned"] == 10
            assert embedded["files_included"] == 8


class TestTarballCreateCLI:
    """CLI integration tests for tarball create command."""

    @pytest.fixture
    def cli_runner(self) -> CliRunner:
        """Create a CLI runner."""
        return CliRunner()

    def test_tarball_create_basic(self, cli_runner: CliRunner, tmp_path: Path) -> None:
        """Test basic tarball create command."""
        # Create valid JATS files
        xml_dir = tmp_path / "xml"
        xml_dir.mkdir()
        (xml_dir / "test.xml").write_text(VALID_JATS)

        output = tmp_path / "corpus.tar.gz"

        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "--xml-dir",
                str(xml_dir),
                "--out",
                str(output),
            ],
        )

        assert result.exit_code == 0, result.output
        assert output.exists()
        assert "Tarball created successfully" in result.output
        assert f"  Size: {output.stat().st_size:,} bytes" in result.output.splitlines()

    @pytest.mark.parametrize(
        ("compression", "name", "read_mode"),
        [
            ("bz2", "x.tar.gz", "r:bz2"),
            ("none", "y.tar.gz", "r:"),
            ("gz", "z.tar.bz2", "r:gz"),
        ],
    )
    def test_explicit_compression_survives_metadata_and_comparison(
        self, cli_runner, tmp_path, compression, name, read_mode
    ):
        from text_fetch.compare import load_corpus_ids

        xml = tmp_path / "PMC123.xml"
        xml.write_text(VALID_JATS)
        output = tmp_path / name
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(tmp_path),
                "-o",
                str(output),
                "--compression",
                compression,
            ],
        )
        assert result.exit_code == 0, result.output
        with tarfile.open(output, read_mode) as archive:
            assert archive.extractfile(xml.name).read() == xml.read_bytes()
            assert (
                json.load(archive.extractfile(".text-fetch/validation_summary.json"))[
                    "files_included"
                ]
                == 1
            )
        _, provenance = read_tarball_provenance(output)
        assert provenance["statistics"]["files_included"] == 1
        assert load_corpus_ids(output)[0] == {"PMC123"}

    def test_metadata_rewrites_stay_on_the_destination_volume(
        self, tmp_path, monkeypatch
    ):
        import tempfile

        volume = tmp_path / "external"
        volume.mkdir()
        xml = volume / "PMC123.xml"
        xml.write_text(VALID_JATS)
        archive = volume / "corpus.tar.gz"
        create_tarball_from_files([xml], archive)

        # Model a system temp directory on a different device from the output.
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        replace = os.replace

        def replace_on_volume(src, dst):
            if Path(src).is_relative_to(volume) != Path(dst).is_relative_to(volume):
                raise OSError(errno.EXDEV, "Cross-device link")
            replace(src, dst)

        monkeypatch.setattr(os, "replace", replace_on_volume)
        embed_validation_summary(archive, {"files_included": 1})
        embed_provenance(archive, {"author": "A"}, {"run": 1}, fetch_log=["done"])
        embed_provenance(archive, None, {"run": 2})
        with tarfile.open(archive) as tar:
            assert set(tar.getnames()) == {
                xml.name,
                ".text-fetch/validation_summary.json",
                ".text-fetch/provenance.json",
            }
            assert tar.extractfile(xml.name).read() == xml.read_bytes()
        assert read_tarball_provenance(archive) == (None, {"run": 2})

    def test_tarball_output_directory_can_become_a_workspace(
        self, cli_runner, tmp_path
    ):
        from text_fetch.workspace import Workspace

        source = tmp_path / "input"
        source.mkdir()
        (source / "PMC1.xml").write_text(VALID_JATS)
        output = tmp_path / "library"
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(source),
                "-o",
                str(output / "export.tar.gz"),
            ],
        )
        assert result.exit_code == 0, result.output
        ws = Workspace.init(output, name="Research library")
        assert ws.manifest.name == "Research library"
        assert ws.is_workspace()
        assert (output / "valid").is_dir()

    def test_workspace_build_bzip2_with_default_name(self, cli_runner, tmp_path):
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "library")
        xml = ws.path / "valid" / "PMC123.xml"
        xml.write_text(VALID_JATS)
        result = cli_runner.invoke(
            cli, ["workspace", "build", str(ws.path), "--compression", "bz2"]
        )
        assert result.exit_code == 0, result.output
        output = ws.path / "library_corpus.tar.gz"
        with tarfile.open(output, "r:bz2") as tar:
            assert tar.extractfile("valid/PMC123.xml").read() == xml.read_bytes()
        assert read_tarball_provenance(output)[0]["workspace"] == "library"

    def test_create_rejects_output_linked_to_csv(self, cli_runner, tmp_path):
        (tmp_path / "paper.xml").write_text(VALID_JATS)
        metadata = tmp_path / "source.csv"
        metadata.write_text("title\nPaper\n")
        output = tmp_path / "export.tar.gz"
        output.hardlink_to(metadata)
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(tmp_path),
                "--csv",
                str(metadata),
                "-o",
                str(output),
            ],
        )
        assert result.exit_code == 1
        assert str(metadata) in result.output
        assert output.samefile(metadata)
        assert output.read_text() == "title\nPaper\n"

    @pytest.mark.parametrize("destination_name", ["valid/PMC1.xml", "export.tar.gz"])
    def test_workspace_build_rejects_input_destination(
        self, cli_runner, tmp_path, destination_name
    ):
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "library")
        xml = ws.path / "valid" / "PMC1.xml"
        xml.write_bytes(VALID_JATS.encode())
        destination = ws.path / destination_name
        if destination != xml:
            destination.hardlink_to(xml)

        result = cli_runner.invoke(
            cli, ["workspace", "build", str(ws.path), "--tarball", destination_name]
        )

        assert result.exit_code == 1
        assert str(xml) in result.output
        assert xml.read_bytes() == VALID_JATS.encode()
        assert destination.samefile(xml)

    @pytest.mark.parametrize(
        "target",
        [".text-fetch/workspace.json", "incomplete/draft.xml", ".expansion_plan.json"],
    )
    @pytest.mark.parametrize("link", ["direct", "hard", "symbolic", "linked-input"])
    def test_workspace_build_protects_metadata_and_excluded_articles(
        self, cli_runner, tmp_path, target, link
    ):
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        ws.add_file(
            "<article>Draft</article>", "10.1234/draft", "pmc", "s", False, "draft.xml"
        )
        source = ws.path / target
        if target == ".expansion_plan.json":
            source.write_text('{"seed_pmcids": ["PMC1"]}', encoding="utf-8")
        original = source.read_bytes()
        destination = source
        if link != "direct":
            destination = tmp_path / "alias.tar.gz"
            if link == "hard":
                destination.hardlink_to(source)
            else:
                try:
                    if link == "linked-input":
                        source.rename(destination)
                        source.symlink_to(destination)
                    else:
                        destination.symlink_to(source)
                except OSError as exc:
                    pytest.skip(f"Symlinks unavailable: {exc}")

        result = cli_runner.invoke(
            cli, ["workspace", "build", str(ws.path), "--tarball", str(destination)]
        )
        assert result.exit_code == 1
        assert str(destination) in result.output
        assert destination.samefile(source)
        assert source.read_bytes() == original
        assert Workspace.load(ws.path).has_doi("10.1234/draft")

    @pytest.mark.parametrize("recursive", [False, True])
    def test_rejects_conflicting_member_names(self, cli_runner, tmp_path, recursive):
        first = tmp_path / "valid" / "paper.xml"
        second = tmp_path / "incomplete" / "paper.xml"
        for article in (first, second):
            article.parent.mkdir()
            article.write_text(
                VALID_JATS.replace("Test Article Title", article.parent.name)
            )
        output = tmp_path / "archive.tar.gz"
        create_tarball_from_files([first], output)
        previous = output.read_bytes()
        args = (
            ["-d", str(tmp_path), "--recursive"]
            if recursive
            else ["-d", str(first.parent), "-d", str(second.parent)]
        )

        result = cli_runner.invoke(
            cli, ["tarball", "create", *args, "--include-incomplete", "-o", str(output)]
        )

        assert result.exit_code == 1
        assert str(first) in result.output and str(second) in result.output
        assert output.read_bytes() == previous
        with tarfile.open(output) as archive:
            assert archive.getnames() == ["paper.xml"]
            assert archive.extractfile("paper.xml").read() == first.read_bytes()

    @pytest.mark.parametrize(
        ("first_name", "second_name"),
        [("Paper.xml", "paper.xml"), ("café.xml", "cafe\u0301.xml")],
    )
    def test_member_names_must_be_distinct_on_mac_and_windows(
        self, cli_runner, tmp_path, first_name, second_name
    ):
        inputs = []
        for directory, name in (("a", first_name), ("b", second_name)):
            path = tmp_path / directory / name
            path.parent.mkdir()
            path.write_text(VALID_JATS)
            inputs.append(path)
        output = tmp_path / "corpus.tar.gz"
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(inputs[0].parent),
                "-d",
                str(inputs[1].parent),
                "-o",
                str(output),
            ],
        )
        assert result.exit_code == 1
        assert "conflicting inputs" in result.output
        for path in inputs:
            assert str(path.parent) in result.output
        assert not output.exists()

    def test_tarball_create_multiple_dirs(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        """Test combining multiple directories."""
        dir1 = tmp_path / "dir1"
        dir2 = tmp_path / "dir2"
        dir1.mkdir()
        dir2.mkdir()

        (dir1 / "file1.xml").write_text("<article/>")
        (dir2 / "file2.xml").write_text("<article/>")

        output = tmp_path / "combined.tar.gz"

        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "--xml-dir",
                str(dir1),
                "--xml-dir",
                str(dir2),
                "--out",
                str(output),
                "--no-validate",
            ],
        )

        assert result.exit_code == 0, result.output

        with tarfile.open(output, "r:gz") as tar:
            names = [n for n in tar.getnames() if n.endswith(".xml")]
            assert len(names) >= 2

    def test_tarball_create_no_files(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        """Test with empty directory."""
        xml_dir = tmp_path / "empty"
        xml_dir.mkdir()

        output = tmp_path / "corpus.tar.gz"

        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "--xml-dir",
                str(xml_dir),
                "--out",
                str(output),
            ],
        )

        assert result.exit_code == 0
        assert "No XML files found" in result.output

    @pytest.mark.parametrize("include_incomplete", [False, True])
    def test_tarball_create_with_validation(
        self, cli_runner: CliRunner, tmp_path: Path, include_incomplete: bool
    ) -> None:
        """Selection, diagnostics and the saved summary agree on each file."""
        xml_dir = tmp_path / "xml"
        incomplete_dir = xml_dir / "incomplete"
        incomplete_dir.mkdir(parents=True)
        (xml_dir / "valid.xml").write_text(VALID_JATS)
        (xml_dir / "refs.xml").write_text(
            "<article><back><ref-list><ref><mixed-citation>"
            "<article-title>Cited paper</article-title>"
            "</mixed-citation></ref></ref-list></back></article>"
        )
        (xml_dir / "broken.xml").write_text("<article>")
        (incomplete_dir / "empty.xml").write_text(INCOMPLETE_JATS)
        output = tmp_path / "corpus.tar.gz"

        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "--xml-dir",
                str(xml_dir),
                "--out",
                str(output),
                "--recursive",
                "--verbose",
                *(["--include-incomplete"] if include_incomplete else []),
            ],
        )

        assert result.exit_code == 0, result.output
        incomplete_count = 2 if include_incomplete else 1
        for label, count in [
            ("Valid", 1),
            ("Incomplete", incomplete_count),
            ("Invalid", 1),
        ]:
            assert f"  {label}: {count}" in result.output.splitlines()
        assert "Incomplete: refs.xml" in result.output
        assert "Invalid: broken.xml" in result.output

        with tarfile.open(output) as archive:
            xml_names = sorted(
                name for name in archive.getnames() if name.endswith(".xml")
            )
            assert xml_names == (
                ["empty.xml", "refs.xml", "valid.xml"]
                if include_incomplete
                else ["valid.xml"]
            )
            member = archive.extractfile(".text-fetch/validation_summary.json")
            assert member is not None
            summary = json.load(member)
        excluded = ["broken.xml"] if include_incomplete else ["broken.xml", "refs.xml"]
        assert summary["excluded_files"] == excluded
        assert summary["files_included"] == len(xml_names)
        assert summary["files_excluded"] == len(excluded)
        assert summary["total_files_scanned"] == 2 + incomplete_count
        assert summary["valid_count"] == 1
        assert summary["incomplete_count"] == incomplete_count
        assert summary["invalid_count"] == 1

    def test_tarball_create_only_incomplete(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        (tmp_path / "empty.xml").write_text(INCOMPLETE_JATS)
        output = tmp_path / "corpus.tar.gz"
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(tmp_path),
                "-o",
                str(output),
                "--include-incomplete",
            ],
        )
        assert result.exit_code == 0, result.output
        with tarfile.open(output) as archive:
            assert "empty.xml" in archive.getnames()

    @pytest.mark.parametrize(
        "remove_input", [False, True], ids=["all-excluded", "no-inputs"]
    )
    def test_empty_selection_preserves_existing_archive_and_fails(
        self, cli_runner: CliRunner, tmp_path: Path, remove_input: bool
    ) -> None:
        source = tmp_path / "article.xml"
        source.write_text(INCOMPLETE_JATS)
        output = tmp_path / "previous.tar.gz"
        args = ["tarball", "create", "-d", str(tmp_path), "-o", str(output)]
        result = cli_runner.invoke(cli, [*args, "--include-incomplete"])
        assert result.exit_code == 0, result.output
        previous = output.read_bytes()

        if remove_input:
            source.unlink()
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 1
        assert "Kept the existing output" in result.output
        assert output.read_bytes() == previous

    def test_replay_selection_with_validation_disabled(
        self, cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "collector's sources"
        incomplete = source / "incomplete"
        incomplete.mkdir(parents=True)
        (incomplete / "broken.nxml").write_text("<article>")
        (source / "other.xml").write_text(VALID_JATS)
        csv = tmp_path / "my records.csv"
        csv.write_text("id\n")
        output = tmp_path / "output.tar.bz2"
        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "-d",
                str(source),
                "-o",
                str(output),
                "--csv",
                str(csv),
                "--compression",
                "bz2",
                "--pattern",
                "*.nxml",
                "--recursive",
                "--no-validate",
                "--include-incomplete",
            ],
        )
        assert result.exit_code == 0, result.output

        _, provenance = read_tarball_provenance(output)
        assert provenance is not None
        argv = provenance["argv"]
        assert argv[0] == "text-fetch"
        assert shlex.split(provenance["command"]) == argv
        output.unlink()
        monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
        replay = subprocess.run(argv, capture_output=True, text=True)
        assert replay.returncode == 0, replay.stderr
        with tarfile.open(output, "r:bz2") as archive:
            assert set(archive.getnames()) == {
                "broken.nxml",
                "metadata.csv",
                ".text-fetch/provenance.json",
                ".text-fetch/validation_summary.json",
            }
            member = archive.extractfile(".text-fetch/validation_summary.json")
            assert member is not None
            summary = json.load(member)
        assert summary["validation_enabled"] is False
        assert summary["files_included"] == 1
        assert summary["files_excluded"] == 0
        assert "valid_count" not in summary

    def test_tarball_create_has_provenance(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        """Test that created tarball has provenance embedded."""
        xml_dir = tmp_path / "xml"
        xml_dir.mkdir()
        (xml_dir / "test.xml").write_text(VALID_JATS)

        output = tmp_path / "corpus.tar.gz"

        result = cli_runner.invoke(
            cli,
            [
                "tarball",
                "create",
                "--xml-dir",
                str(xml_dir),
                "--out",
                str(output),
            ],
        )

        assert result.exit_code == 0, result.output

        # Verify provenance and validation summary are embedded
        with tarfile.open(output, "r:gz") as tar:
            names = tar.getnames()
            assert ".text-fetch/provenance.json" in names
            assert ".text-fetch/validation_summary.json" in names
